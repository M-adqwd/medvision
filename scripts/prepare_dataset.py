"""把下载到的公开数据集规范成平台要求的「类别名/图片」结构。

平台只吃一种目录布局，所以外部数据集必须先归一化：
递归找出所有「直接含图片的目录」，目录名即类别名，同名类别跨子集合并。
需要排除的（掩膜、标注图）用 EXCLUDE 里的正则挡掉。

输出：data/ready/<name>/<class>/<file>
"""
from __future__ import annotations

import re
import shutil
import sys
import zipfile
from collections import Counter
from pathlib import Path

IMPORT_DIR = Path(__file__).resolve().parent.parent / "data" / "imports"
READY_DIR = Path(__file__).resolve().parent.parent / "data" / "ready"
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

# 这些目录名不是类别，只是数据集的容器
NON_CLASS = {
    "images", "image", "train", "test", "training", "testing", "val", "valid",
    "validation", "dataset-master", "dataset2-master", "dataset", "data",
    "imgs", "raw", "original", "jpg", "png",
}

SPEC = {
    "brain_mri": {
        # 官方给了 Training/Testing，本平台自己重新切分，所以两边合并后再分层
        "exclude": r"(^|/)_",
        "alias": {"notumor": "notumor", "no_tumor": "notumor"},
    },
    "blood_cells": {
        "exclude": r"(__MACOSX|\.DS_Store)",
        "alias": {},
    },
    "breast_us": {
        # BUSI 每张图配一张掩膜，掩膜不能当样本
        "exclude": r"_mask\.(png|jpg|jpeg)$",
        "alias": {},
    },
}


def norm_class(name: str) -> str:
    s = name.strip().lower().replace(" ", "_").replace("-", "_")
    return re.sub(r"_+", "_", s)


def extract(zip_path: Path, out: Path) -> Path:
    flag = out / ".ok"
    if flag.exists():
        return out
    out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(out)
    flag.write_text("1")
    return out


def collect(root: Path, name: str) -> dict[str, list[Path]]:
    spec = SPEC.get(name, {})
    bad = re.compile(spec.get("exclude") or r"$^")
    alias = spec.get("alias") or {}
    buckets: dict[str, list[Path]] = {}
    for d in [root, *[p for p in root.rglob("*") if p.is_dir()]]:
        files = [f for f in d.iterdir()
                 if f.is_file() and f.suffix.lower() in EXTS]
        if not files:
            continue
        cls = norm_class(d.name)
        if cls in NON_CLASS:
            continue
        cls = alias.get(cls, cls)
        for f in files:
            if bad.search(f.name) or bad.search(f.as_posix()):
                continue
            buckets.setdefault(cls, []).append(f)
    return buckets


def materialize(name: str, buckets: dict[str, list[Path]]) -> Path:
    dst = READY_DIR / name
    if dst.exists():
        shutil.rmtree(dst)
    total = 0
    for cls, files in sorted(buckets.items()):
        cdir = dst / cls
        cdir.mkdir(parents=True, exist_ok=True)
        seen = set()
        for f in files:
            key = f.name
            if key in seen:            # 跨子集同名文件，加前缀避免覆盖
                key = f"{f.parent.name}_{f.name}"
            seen.add(key)
            target = cdir / key
            try:
                target.hardlink_to(f)
            except OSError:
                shutil.copy2(f, target)
            total += 1
    print(f"{name}: {total} 张 → {dst}")
    for cls, n in sorted(Counter({c: len(v) for c, v in buckets.items()}).items()):
        print(f"  {cls:<16} {n}")
    return dst


def main(only: str | None = None) -> None:
    for name in SPEC:
        if only and name != only:
            continue
        zp = IMPORT_DIR / f"{name}.zip"
        if not zp.exists():
            print(f"{name}: 缺少 {zp}")
            continue
        root = extract(zp, IMPORT_DIR / f"{name}_x")
        buckets = collect(root, name)
        if not buckets:
            print(f"{name}: 没找到类别目录，检查结构")
            continue
        materialize(name, buckets)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
