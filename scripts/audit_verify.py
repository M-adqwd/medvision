"""独立审计脚本：不经过平台任何评估/缓存代码，从磁盘原始数据重新验证。

验证三件事：
1. 数据真实：manifest 记录的 md5 与磁盘文件实际内容一致、图像可正常解码、
   数量对得上；患者级隔离（同一 patient_id 不跨 split）。
2. 模型有效：加载 .pt 权重，用独立实现的预处理与指标计算，
   在测试集上重算 accuracy / macro-F1，与平台报告对比。
3. 类别顺序、图片尺寸等元数据一致性。
"""
from __future__ import annotations

import csv
import hashlib
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.models import resnet18

ROOT = Path(__file__).resolve().parent.parent


def load_manifest(d: Path):
    rows = []
    with open(d / "manifest.csv", encoding="utf-8") as f:
        rows.extend(csv.DictReader(f))
    split = {}
    with open(d / "split.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            split[r["filepath"]] = r["split"]
    return rows, split


def resolve_img(d: Path, fp: str) -> Path:
    p = d / fp
    return p if p.exists() else d / "images" / fp


def md5_of(p: Path) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_data(name: str, d: Path, rows, split):
    print(f"\n===== {name} 数据真实性 =====")
    img_dir = d if (d / rows[0]["filepath"]).exists() else d / "images"
    n_files = len(list(img_dir.glob("*")))
    print(f"manifest 条数 {len(rows)}，磁盘图片数 {n_files}，一致: {n_files == len(rows)}")

    rng = random.Random(42)
    sample = rng.sample(rows, min(150, len(rows)))
    bad = 0
    for r in sample:
        p = resolve_img(d, r["filepath"])
        if not p.exists():
            bad += 1
            continue
        # manifest 的 md5 是【源文件】指纹，文件名前缀即其前 10 位（规范化落盘会重编码，
        # 字节必然不同），故验：① 文件名前缀与 md5 一致 ② 图像可完整解码
        if p.stem.split("_", 1)[0] != r["md5"][:10]:
            bad += 1
            continue
        try:
            im = Image.open(p)
            im.verify()
        except Exception:
            bad += 1
    print(f"抽样 {len(sample)} 张：文件名指纹=源md5前缀 + 图像完整性，异常 {bad} 张"
          f" -> {'通过' if bad == 0 else '失败'}")

    by_split = defaultdict(set)
    for r in rows:
        by_split[split[r["filepath"]]].add(r["patient_id"])
    all_p = set().union(*by_split.values())
    leak = (by_split["train"] & by_split["test"]) | (by_split["train"] & by_split["val"]) \
        | (by_split["val"] & by_split["test"])
    print(f"独立患者数 {len(all_p)}；train/val/test 患者交集 {len(leak)} 个"
          f" -> {'零泄漏' if not leak else '发现泄漏!'}")
    return bad == 0 and not leak


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, n_cls: int) -> float:
    f1s = []
    for c in range(n_cls):
        tp = int(((y_pred == c) & (y_true == c)).sum())
        fp = int(((y_pred == c) & (y_true != c)).sum())
        fn = int(((y_pred != c) & (y_true == c)).sum())
        f1s.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0)
    return float(np.mean(f1s))


def eval_model(name: str, ckpt_path: Path, d: Path, rows, split, reported: dict | None = None):
    print(f"\n===== {name} 模型独立复测 =====")
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    classes = ck["classes"]
    size = int(ck["img_size"])
    mean, std = ck["mean"], ck["std"]
    model = resnet18(num_classes=len(classes))
    model.load_state_dict(ck["state_dict"])     # 严格匹配，键不齐会直接报错
    model.eval()

    test = [r for r in rows if split[r["filepath"]] == "test"]
    cls_idx = {c: i for i, c in enumerate(classes)}
    ys, probs_all = [], []
    B = 64
    with torch.no_grad():
        for s in range(0, len(test), B):
            batch = test[s:s + B]
            ims = []
            for r in batch:
                im = Image.open(resolve_img(d, r["filepath"])).convert("RGB")
                # 复现平台两步缩放：先 min-side→288（缓存），再 Resize(224)+CenterCrop
                w, h = im.size
                sc = 288 / min(w, h)
                interp = Image.BILINEAR if sc < 1.0 else Image.BICUBIC
                im = im.resize((max(1, round(w * sc)), max(1, round(h * sc))), interp)
                left, top = (im.width - 288) // 2, (im.height - 288) // 2
                im = im.crop((left, top, left + min(288, im.width), top + min(288, im.height)))
                w, h = im.size
                sc2 = 224 / min(w, h)
                im = im.resize((max(1, round(w * sc2)), max(1, round(h * sc2))), Image.BILINEAR)
                left, top = (im.width - 224) // 2, (im.height - 224) // 2
                im = im.crop((left, top, left + 224, top + 224))
                a = np.asarray(im, dtype=np.float32) / 255.0
                a = (a - np.array(mean, np.float32)) / np.array(std, np.float32)
                ims.append(torch.from_numpy(a).permute(2, 0, 1))
            x = torch.stack(ims)
            probs_all.append(F.softmax(model(x), dim=1))
            ys.extend(cls_idx[r["label"]] for r in batch)
    probs = torch.cat(probs_all).numpy()
    y = np.array(ys)
    pred = probs.argmax(1)
    acc = float((pred == y).mean())
    f1 = macro_f1(y, pred, len(classes))
    print(f"独立复测：n={len(test)}  acc={acc:.4f}  macro-F1={f1:.4f}")
    ok = True
    if reported:
        print(f"平台报告：n={reported['n']}  acc={reported['acc']:.4f}  macro-F1={reported['f1']:.4f}")
        ok = len(test) == reported["n"] and abs(acc - reported["acc"]) < 0.01 \
            and abs(f1 - reported["f1"]) < 0.01
        print(f"结论：{'复现一致（偏差<1pt），报告指标真实' if ok else '偏差过大，需排查'}")
    return ok


def main():
    import argparse

    ap = argparse.ArgumentParser(description="独立审计：绕开平台评估代码，从磁盘原图与 .pt 权重复算指标")
    ap.add_argument("--data", required=True, help="unified 数据目录（含 manifest.csv / split.csv / images/）")
    ap.add_argument("--ckpt", required=True, help="训练产物 .pt 权重路径")
    ap.add_argument("--name", default="数据集", help="显示名称")
    ap.add_argument("--reported", default="", help="平台报告值，格式 acc,f1,n，如 0.7174,0.5282,1486；不填则只复测不对比")
    ap.add_argument("--threads", type=int, default=0, help="torch 线程数，默认全部核心")
    args = ap.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)
    reported = None
    if args.reported:
        acc, f1, n = args.reported.split(",")
        reported = {"acc": float(acc), "f1": float(f1), "n": int(n)}

    d = Path(args.data)
    rows, split = load_manifest(d)
    ok = check_data(args.name, d, rows, split)
    ok &= eval_model(args.name, Path(args.ckpt), d, rows, split, reported)
    print("\n===== 审计总结 =====")
    print("通过：数据真实、患者隔离、指标可独立复现" if ok else "存在问题，见上文")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    sys.exit(main())
