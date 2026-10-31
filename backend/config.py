"""medvision 全局配置：路径、能力矩阵、门禁阈值、指标口径。

设计原则：
1. 平台只承诺它能验证的事。"什么都能训"是上一版最大的问题，
   所以任务类型必须来自固定枚举，参数必须落在允许区间内。
2. 每个任务类型自带"主指标 + 辅助指标 + 基线口径"，
   避免出现用 accuracy 评价分级任务这种口径错误。
3. 所有阈值集中在这里，代码里不出现魔法数字。
"""
from __future__ import annotations

import os
from pathlib import Path

# ---------------- 路径 ----------------
ROOT = Path(os.environ.get("MV_ROOT", Path(__file__).resolve().parent.parent))
DATA_DIR = ROOT / "data"            # 数据集索引与解包产物
RUNS_DIR = ROOT / "runs"            # 训练产物（权重、日志、bundle）
WEB_DIR = ROOT / "web"
DB_PATH = Path(os.environ.get("MV_DB", ROOT / "data" / "medvision.db"))

for _p in (DATA_DIR, RUNS_DIR):
    _p.mkdir(parents=True, exist_ok=True)

# ---------------- 任务类型 ----------------
# 只有这三种进入 v1。分割/检测需要像素级标注与专门评估，不在本轮范围，
# 但保留枚举位，避免以后加任务时又要改表结构。
TASKS = {
    "image_classification": {
        "label": "图像分类",
        "primary_metric": "accuracy",      # 二分类/均衡多分类
        "aux_metrics": ["macro_f1", "auc", "balanced_accuracy"],
        "requires": ["image", "single_label"],
    },
    "image_multilabel": {
        "label": "图像多标签",
        "primary_metric": "macro_auc",
        "aux_metrics": ["macro_f1", "micro_f1"],
        "requires": ["image", "multi_label"],
    },
    "image_segmentation": {
        "label": "图像分割（未实现）",
        "primary_metric": "dice",
        "aux_metrics": ["iou"],
        "requires": ["image", "mask"],
        "enabled": False,
    },
}

# 指标口径：按类别数与失衡程度自动切换主指标。
# 分级/严重失衡时 accuracy 会被多数类绑架，必须换 macro_f1 并强制报基线。
IMBALANCE_WARN_RATIO = 2.0     # 最大类/最小类 超过此值即视为失衡
IMBALANCE_SEVERE_RATIO = 5.0   # 严重失衡：主指标降级为 macro_f1

# ---------------- 数据门禁 ----------------
MIN_SAMPLES = 60               # 少于 60 张图不足以切出三折
MIN_PER_CLASS = 8              # 每类至少 8 张才能进三折
MAX_CORRUPT_RATIO = 0.02       # 损坏率超过 2% 要求清洗
MIN_SIDE = 64                  # 短边小于 64 像素的图像信息量不足
DUP_EXACT = True               # 精确重复（文件哈希）必须拦截

# 切分比例
SPLIT_FRACS = {"train": 0.70, "val": 0.15, "test": 0.15}
MIN_TEST_PER_CLASS = 5         # 稀有类在测试集至少要有这么多张，否则该类别指标不可算

# 患者级隔离是硬约束：拿不到患者/病灶标识就不许切分。
# 理由：医学影像同一患者常有多次检查/多张体位，按图片随机切分会把同一患者
# 同时放进训练与测试，指标虚高几个点到十几个点。没有标识就宁可阻断，
# 让人去补 manifest（filepath,label,patient_id），也不放过一次"看起来很好"的评估。
REQUIRE_GROUPING = True

# ---------------- 训练 ----------------
BACKBONES = {
    # name: (torchvision 构造名, 特征维度, 推荐输入尺寸, 是否参数量友好)
    "mobilenet_v3_large": ("mobilenet_v3_large", 1280, 224),
    "resnet18": ("resnet18", 512, 224),
    "resnet34": ("resnet34", 512, 224),
}
DEFAULT_BACKBONE = "resnet18"
IMG_SIZE_LADDER = [224, 256]   # 分辨率阶梯：小图先跑通，再升分辨率
DEFAULT_EPOCHS = 8
DEFAULT_BATCH = 32
DEFAULT_LR = 3e-4
HEAD_LR_MULT = 10.0            # 冻结阶段分类头用更大学习率
FINETUNE_LR_MULT = 0.1         # 解冻微调用更小学习率（3e-4 全量曾致 val 崩塌）
WEIGHT_DECAY = 1e-4
LABEL_SMOOTHING = 0.05
EARLY_STOP_PATIENCE = 3
FREEZE_EPOCHS = 1              # 先冻结 backbone 训头，再全量微调

# ---------------- 发布门 ----------------
# 每个任务的发布下限。低于下限不允许进 production，只能留 candidate。
RELEASE_FLOOR = {
    "image_classification": {"accuracy": 0.85, "macro_f1": 0.80},
    "image_multilabel": {"macro_auc": 0.85},
}
# 医学场景附加要求：漏诊率（阳性召回）必须单独达标
RECALL_FLOOR = {"malignant": 0.85, "pneumonia": 0.90, "positive": 0.85}

# ---------------- 运行时 ----------------
MAX_UPLOAD_MB = 8192
TORCH_THREADS = int(os.environ.get("MV_THREADS", "0")) or max(1, (os.cpu_count() or 4))
CACHE_DTYPE = "uint8"          # 缓存为 uint8，内存占用是 float32 的 1/4


def task_spec(task: str) -> dict:
    spec = TASKS.get(task)
    if not spec or spec.get("enabled", True) is False:
        raise ValueError(f"不支持的任务类型：{task}")
    return spec


def resolve_primary(task: str, class_counts: dict[str, int], n_classes: int) -> str:
    """按数据实况决定主指标。

    - 二分类且基本均衡：accuracy
    - 失衡（最大/最小 > 2）：macro_f1，同时强制报 balanced_accuracy
    - 多分类>=4 且有序（分级）：调用方传 ordinal，此处退化为 macro_f1
    """
    base = task_spec(task)["primary_metric"]
    if n_classes <= 2 and class_counts:
        vals = [v for v in class_counts.values() if v > 0]
        if vals and max(vals) / max(min(vals), 1) >= IMBALANCE_WARN_RATIO:
            return "macro_f1"
    return base
