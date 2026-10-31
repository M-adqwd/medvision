# -*- coding: utf-8 -*-
"""统一数据集中间层 CLI。

用法示例：
  # 完整九道工序（肺炎目录，xray）
  python scripts/build_unified.py --name pneumonia_cxr --kind directory \
      --path ~/datasets/chest_xray --modality xray --route full

  # ready 路：官方切分目录（train/test/…）
  python scripts/build_unified.py --name my_ready_ds --kind directory \
      --path ~/datasets/ready_ds --modality fundus --route ready

  # ready 路：MedMNIST npz
  python scripts/build_unified.py --name dermamnist --kind medmnist_npz \
      --path ~/datasets/dermamnist_224.npz --modality dermoscopy --route ready

  # manifest（业务自积攒数据）
  python scripts/build_unified.py --name my_clinic --kind manifest \
      --path ~/datasets/manifest.csv --modality xray --route full
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))

import unified  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="把原始数据集处理成统一训练数据集")
    ap.add_argument("--name", required=True)
    ap.add_argument("--kind", required=True,
                    choices=["directory", "manifest", "medmnist_npz", "zip", "auto"])
    ap.add_argument("--path", required=True)
    ap.add_argument("--modality", default="xray", choices=unified.MODALITIES)
    ap.add_argument("--route", default="full", choices=["full", "ready"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out-root", default=None)
    args = ap.parse_args()

    try:
        res = unified.build_unified(args.name, args.kind, args.path, args.modality,
                                    route=args.route, seed=args.seed,
                                    out_root=args.out_root, workers=args.workers)
    except unified.UnifyError as e:
        print(json.dumps({"error": {"code": e.code, "message": e.message, "hint": e.hint}},
                         ensure_ascii=False, indent=2))
        sys.exit(1)
    print(json.dumps({"out_dir": res["out_dir"],
                      "gate": res["gate"]["status"],
                      "issues": res["gate"]["issues"],
                      "n": res["profile"]["n_samples"],
                      "classes": res["profile"]["class_counts"],
                      "patients": res["profile"]["n_patients"],
                      "seconds": res["profile"]["seconds"]},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
