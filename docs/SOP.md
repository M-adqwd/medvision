# MedVision 训练平台 SOP v1

医学影像模型从数据进来到模型退役的完整链路。这份文档描述的是**代码里真实存在的门禁**，
不是理想流程——每条规矩对应的错误码都能在 `backend/` 里找到实现。

---

## 0. 设计前提

| 前提 | 后果 |
|---|---|
| 只有 CPU（20 逻辑核，无 GPU） | 主干网络限 resnet18/34、mobilenet_v3_large，输入尺寸阶梯 224→256，不做大模型 |
| 医学场景，漏诊代价远高于误诊 | 主指标之外强制报阳性类召回；发布门单独卡召回下限 |
| 类别普遍失衡（肺炎 73:27、HAM10000 类间差 60 倍） | 任何指标必须同时给出多数类基线，不报基线的指标视为无效 |
| 同一患者常有多张影像 | **患者级分组隔离是硬门禁**，拿不到患者标识就不许切分（E4110） |

---

## 1. 九道门

```
G0 预检 → G1 画像 → G2 切分 → G3 训练准入 → G4 评估 → G5 发布 → G6 部署 → G7 退役 → G8 回归
```

### G0 预检（`imaging.register`）

进来先问三件事：文件是不是真图像、路径有没有越界、内容是不是重复。

- 解码探测只读文件头（PIL `Image.open` 不解码像素），11k 张约 10 秒
- 内容哈希（SHA-256）去重，跨类别重复直接判标注冲突 → `E1211` block
- 离线增广副本识别：`原图名_数字` 且主名确实在索引里，才算副本
- 三种入口：目录扫描（类别名/图片）、zip 包、**manifest.csv（filepath,label,patient_id）**

### G1 画像与门禁（`imaging.profile` / `imaging.gate`）

| 检查 | 阈值 | 不通过 |
|---|---|---|
| 有效样本数 | ≥ 60 | `E1201` block |
| 类别数 | ≥ 2 | `E1202` block |
| 每类样本 | ≥ 8 | `E1203` block |
| 损坏率 | ≤ 2% | `E1204` block（低于上限仅 `W1204` 警告并自动排除） |
| 最短边 | ≥ 64px | `W1205` 警告 |
| 内容重复 | 任意 | `W1206` 警告，切分时按患者整组隔离 |

### G2 切分（`splitting.plan_splits`）

默认 70/15/15，**按患者整组分配**，稀有类优先保障下限。

自证四条，任一不满足即 block：

| 判据 | 错误码 |
|---|---|
| 三折索引无交集 | `E4101` |
| 三折并集等于总数 | `E4102` |
| 三折均非空 | `E4103` |
| train/val/test 之间患者零重叠 | `E4104` |
| 每类在训练集出现 | `E4105` |
| **无患者/病例列** | `E4110` block（`REQUIRE_GROUPING=True`） |

`E4110` 是这套 SOP 最重要的一条：宁可不训，也不接受"同一患者跨折"的假指标。
补一份 manifest 就能通过，成本很低；而一个虚高 10 个点的 auc 会误导整个项目。

### G3 训练准入（`api.create_run`）

- 画像门禁 `needs_fix` → `E5002`，不允许"先训着看看"
- backbone 必须在能力矩阵内 → `E5003`
- 切分必须是已固化且未 blocked 的记录 → `E5004`

### G4 评估（`evaluate.classification_metrics`）

输出：混淆矩阵、per-class P/R/F1/support、AUC、平衡准确率、**多数类基线**、相对增益。

二分类额外给两个工作点：Youden J 最优点，以及敏感度 95% 的阈值（临床上更常用）。

主指标口径（`config.TASKS` + 失衡比）：

```
多标签       → macro-AUC（OVR）
失衡比 ≥ 5   → macro-F1（accuracy 会被多数类绑架）
其余         → accuracy
```

### G5 发布门（`registry.release`）

必须同时满足：

1. `accuracy ≥ 0.85` 且 `macro_f1 ≥ 0.80`（分类任务）
2. 阳性类召回 ≥ 下限（pneumonia 0.90 / malignant 0.85 / positive 0.85，类别名大小写不敏感匹配）
3. 存在切分记录且其门禁不是 blocked（`E6103`/`E6104`）
4. 模型包能生成且校验通过（`E6106`）

任何一项不过 → stage 置 `rejected`，并记录 blocks。`force=True` 只能跳过打包检查，不能跳过指标。

### G6 部署

`build_bundle` 产出：`weights.pt` + `model_card.md` + `manifest.json`（含类别、输入尺寸、归一化参数、
训练集/切分哈希、指标快照）。推理入口 `registry.predict_bytes` 与训练用同一套预处理，
避免"训练时 BGR、推理时 RGB"这类经典事故。

### G7 退役 / G8 回归

退役要求给出替代模型且替代模型处于 production（`E6200`/`E6201`）。
`registry.smoke` 用固定输入跑一次前向，确认权重可加载、输出维度与类别数一致。

---

## 2. 数据契约

### 目录模式

```
<root>/
  <class_a>/img1.jpg
  <class_b>/img2.jpg
```

患者标识从文件名推断（`NORMAL2-IM-0007` / `person157` / `patient_12` / `case_003`…）。
推不出来时每张图自成一组，这会触发 `E4110`。

### manifest 模式（推荐）

```csv
filepath,label,patient_id
glioma/Tr-gl_0001.jpg,glioma,P00012
no_tumor/Tr-ns_0007.jpg,no_tumor,P00012
```

`filepath` 相对 `<root>`；`patient_id` 可以是患者号、病灶号（HAM10000 的 `lesion_id`）、
就诊号——只要保证"同一个人/同一个病灶"取值相同即可。

---

## 3. 错误码分区

| 段 | 含义 | 典型码 |
|---|---|---|
| E1xxx | 数据接入与画像 | E1101 路径不存在 / E1107 manifest 缺失 / E1110 文件找不到 / E1201..E1204 画像阻断 |
| E4xxx | 切分 | E4100 方案未过门禁 / E4104 患者跨折 / E4110 无患者标识 |
| E5xxx | 训练 | E5002 数据集未过门禁 / E5003 不支持的 backbone / E5004 切分不可用 |
| E6xxx | 发布与推理 | E6102 指标未达下限 / E6103 缺切分记录 / E6106 打包失败 / E6200 退役条件不满足 |

统一错误信封：

```json
{"error": {"code": "E4104", "message": "...", "hint": "...", "details": {}}}
```

---

## 4. 验证记录

| 数据集 | 模态 | 分组依据 | 测试集 | 准确率 | 基线 |
|---|---|---|---|---|---|
| Kermany Chest X-Ray（去重后 5824 张） | 胸片 | 文件名患者号（1443+1674） | 871 | 95.41% | 72.79% |
| HAM10000 | 皮肤镜 | `lesion_id` | 见 `runs/reports/` | — | — |
| ODIR-5K | 眼底 | `patient_id` | 见 `runs/reports/` | — | — |
| NIH ChestX-ray14（3 个分片） | 胸片 | `Patient ID` | 见 `runs/reports/` | — | — |

报告统一落在 `runs/reports/<name>.json`，含切分明细、per-class 指标、混淆矩阵与门禁结论。
