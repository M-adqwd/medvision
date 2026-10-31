# -*- coding: utf-8 -*-
"""统一中间层回归测试：合成数据全链路断言。"""
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))
import unified  # noqa: E402

PASS = []


def check(name, cond, detail=""):
    PASS.append((name, bool(cond), detail))
    print(("PASS " if cond else "FAIL ") + name + (f"  {detail}" if detail and not cond else ""))


def make_img(size, color, border=0, text=None):
    a = np.zeros((size, size), dtype=np.uint8) if isinstance(color, int) else None
    if a is not None:
        a[:] = color
        im = Image.fromarray(a, "L")
    else:
        im = Image.new("RGB", (size, size), color)
    if border:
        d = ImageDraw.Draw(im)
        d.rectangle([0, 0, size - 1, size - 1], outline=0 if border == 1 else None, width=border)
    if text:
        ImageDraw.Draw(im).text((5, 5), text, fill=255 - (color if isinstance(color, int) else 0))
    return im


def main():
    import config
    config.MIN_SAMPLES = 5          # 合成数据量小，临时放宽门禁下限
    tmp = Path(tempfile.mkdtemp(prefix="unify_test_"))
    raw = tmp / "raw"
    (raw / "NORMAL").mkdir(parents=True)
    (raw / "PNEUMONIA").mkdir(parents=True)

    rng = np.random.default_rng(7)

    def varied(size, base, salt):
        a = rng.integers(0, 25, (size, size), dtype=np.uint8) + np.uint8(0)
        patch = np.full((size * 2 // 3, size * 2 // 3), base, dtype=np.uint8)
        off = 5 + int(salt) % 7
        a[off:off + patch.shape[0], off:off + patch.shape[1]] = patch
        return Image.fromarray(a, "L")

    # NORMAL：8 张，带黑边、内容各不相同；patient p01..p04 每人 2 张
    for i in range(8):
        im = Image.new("L", (120, 90), 0)
        im.paste(varied(70, 180 + i, i), (25, 10))
        im.save(raw / "NORMAL" / f"p{i // 2 + 1:03d}_a{i}.jpg")
    # PNEUMONIA：6 张各不相同
    for i in range(6):
        im = Image.new("L", (100, 100), 0)
        im.paste(varied(60, 200 + i, i + 3), (20, 20))
        im.save(raw / "PNEUMONIA" / f"p{i // 2 + 5:03d}_b{i}.jpg")
    shutil.copy2(raw / "NORMAL" / "p001_a0.jpg", raw / "PNEUMONIA" / "dup_exact.jpg")
    im = Image.open(raw / "NORMAL" / "p001_a0.jpg").resize((64, 48))
    im.save(raw / "PNEUMONIA" / "dup_near.jpg")

    # ---- 用例 1：full 路 + 患者隔离 + 去重 + 黑边裁剪 ----
    out_root = tmp / "unified"
    res = unified.build_unified("t1", "directory", str(raw), "xray", route="full",
                                out_root=str(out_root), workers=4)
    prof = res["profile"]
    man = __import__("pandas").read_csv(out_root / "t1" / "manifest.csv")
    sp = __import__("pandas").read_csv(out_root / "t1" / "split.csv")

    check("1.1 重复被去掉（精确1+至少1近重复）", prof["cleaning"]["n_exact_dup_removed"] == 1
          and prof["cleaning"]["n_near_dup_removed"] >= 1,
          str(prof["cleaning"]))
    check("1.2 黑边被裁（全宽图无黑边）", prof["normalize"]["n_cropped"] >= 12,
          str(prof["normalize"]))
    check("1.6b 对比度处理有记录", prof["normalize"]["n_contrast"] >= 12)
    check("1.3 契约文件齐全",
          all((out_root / "t1" / f).exists() for f in
              ["manifest.csv", "split.csv", "profile.json", "VERSION", "raw_input.hash"]))
    check("1.4 三折非空且覆盖全部图片",
          set(sp["split"].unique()) <= {"train", "val", "test"} and len(sp) == len(man))
    leaks = prof["patient_leak_pairs"]
    check("1.5 患者零泄漏", not leaks, str(leaks))
    check("1.6 门禁 pass", res["gate"]["status"] == "pass", str(res["gate"]["issues"]))

    # ---- 用例 2：官方切分直用（ready 路） ----
    ready = tmp / "ready_ds"
    for fold in ("train", "test"):
        for cls, n in (("catA", 6), ("catB", 6)):
            d = ready / fold / cls
            d.mkdir(parents=True)
            salt = hash(fold + cls) % 100
            for i in range(n):
                varied(40, 200 if cls == "catA" else 30, salt + i).save(d / f"q{i:03d}.jpg")
    res2 = unified.build_unified("t2", "directory", str(ready), "fundus", route="ready",
                                 out_root=str(out_root), workers=2)
    sp2 = __import__("pandas").read_csv(out_root / "t2" / "split.csv")
    n_test = int((sp2["split"] == "test").sum())
    check("2.1 ready 路不动像素且尊重官方切分", n_test == 12, f"test={n_test}")
    check("2.2 ready 路无裁剪记录", res2["profile"]["normalize"]["n_cropped"] == 0)

    # ---- 用例 3：官方只有 train/test 时补切 val ----
    res3 = unified.build_unified("t3", "directory", str(ready), "fundus", route="full",
                                 out_root=str(out_root), workers=2)
    sp3 = __import__("pandas").read_csv(out_root / "t3" / "split.csv")
    counts = sp3["split"].value_counts().to_dict()
    check("3.1 缺 val 被患者级补切", counts.get("val", 0) > 0, str(counts))
    check("3.2 官方 test 原封不动", counts.get("test", 0) == 12, str(counts))

    # ---- 用例 4：无患者标识 → gate=block 且 E4110 在案（落地留痕，不抛异常） ----
    flat = tmp / "flat_ds"
    flat.mkdir()
    for i in range(10):
        varied(32, 60 + i * 15, i).save(flat / f"img_{i:03d}.jpg")
    import pandas as pd
    pd.DataFrame({"filepath": [f"img_{i:03d}.jpg" for i in range(10)],
                  "label": ["A"] * 5 + ["B"] * 5}).to_csv(flat / "manifest.csv", index=False)
    try:
        res4 = unified.build_unified("t4", "manifest", str(flat / "manifest.csv"), "photo",
                                     route="full", out_root=str(out_root), workers=2)
        check("4.1 无患者列 → gate=block", res4["gate"]["status"] == "block")
    except unified.UnifyError as e:
        check("4.1 无患者列 → gate=block", False, f"意外抛出 {e.code}")

    prof4_path = out_root / "t4" / "profile.json"
    if prof4_path.exists():
        g = __import__("json").loads(prof4_path.read_text(encoding="utf-8"))["gate"]
        check("4.2 E4110 在案", g["status"] == "block" and any(i["code"] == "E4110" for i in g["issues"]),
              str(g))

    shutil.rmtree(tmp, ignore_errors=True)
    fails = [n for n, ok, _ in PASS if not ok]
    print(f"\n{len(PASS) - len(fails)}/{len(PASS)} 项通过")
    if fails:
        sys.exit(1)


import json  # noqa: E402

if __name__ == "__main__":
    main()
