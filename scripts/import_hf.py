"""把 HuggingFace 的 parquet 数据集落成「图片目录 + manifest.csv」。

平台要求 manifest 三列：filepath / label / patient_id。
这三份数据集恰好都自带患者级标识：
  ham10000  → lesion_id（同一病灶反复拍照，必须整组隔离）
  odir      → patient_id（同一患者左右眼成对）
  nih_cxr   → Patient ID（同一患者多次投照）

图片统一转成 RGB JPEG，避免调色板/灰度/16bit 在训练时炸通道数。
"""
from __future__ import annotations

import io
import json
import sys
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image

HF_DIR = Path(__file__).resolve().parent.parent / "data" / "hf"
READY_DIR = Path(__file__).resolve().parent.parent / "data" / "ready"

# name: (label 列, patient 列, id 列或 None, 标签变换)
SPEC = {
    "ham10000": ("dx", "lesion_id", "image_id", None),
    "odir": ("label", "patient_id", None, None),
    "nih_cxr": ("label", "Patient ID", None, "binary_finding"),
}


def to_label(v, mode: str | None) -> str:
    if mode == "binary_finding":
        # 原始是 14 个发现的 list；这里做「正常 / 有异常」筛查二分类
        items = v if isinstance(v, list) else [v]
        items = [str(x).strip().lower() for x in items if x]
        if not items or items == ["no finding"]:
            return "normal"
        return "finding"
    return str(v).strip().lower().replace(" ", "_")


def convert_one(name: str, src_dir: Path, out_dir: Path) -> dict:
    label_col, pid_col, id_col, mode = SPEC[name]
    rows, skipped = [], 0
    files = sorted(src_dir.glob("*.parquet"))
    if not files:
        raise SystemExit(f"{name}: {src_dir} 下没有 parquet")
    for fp in files:
        t = pq.read_table(fp)
        cols = t.column_names
        data = t.to_pylist()
        for i, r in enumerate(data):
            img = r.get("image") or {}
            raw = img.get("bytes")
            if not raw:
                skipped += 1
                continue
            label = to_label(r.get(label_col), mode)
            pid = str(r.get(pid_col) or "").strip()
            if not pid or pid.lower() == "nan":
                pid = f"{name}_nopid_{i}"
            rid = str(r.get(id_col)) if id_col else f"{fp.stem}_{i}"
            rel = f"{label}/{rid}.jpg"
            dst = out_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            try:
                with Image.open(io.BytesIO(raw)) as im:
                    im.convert("RGB").save(dst, "JPEG", quality=92)
            except Exception:  # noqa: BLE001
                skipped += 1
                continue
            rows.append((rel, label, pid))
        print(f"  {fp.name}: {len(data)} 条，累计 {len(rows)}", flush=True)

    man = out_dir / "manifest.csv"
    with open(man, "w", encoding="utf-8", newline="") as f:
        f.write("filepath,label,patient_id\n")
        for rel, label, pid in rows:
            f.write(f"{rel},{label},{pid}\n")
    dist = Counter(r[1] for r in rows)
    pats = len({r[2] for r in rows})
    return {"name": name, "n": len(rows), "skipped": skipped,
            "classes": dict(dist), "patients": pats,
            "images_per_patient": round(len(rows) / max(pats, 1), 2),
            "manifest": str(man)}


def main(only: str | None = None) -> None:
    summary = []
    for name in SPEC:
        if only and name != only:
            continue
        src = HF_DIR / name
        out = READY_DIR / name
        out.mkdir(parents=True, exist_ok=True)
        print(f"[{name}] 解包 → {out}", flush=True)
        summary.append(convert_one(name, src, out))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
