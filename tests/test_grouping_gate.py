"""回归：患者级隔离是硬门禁。

三个断言：
1. 有患者列 → group_stratified，且三折患者零交集；
2. 没有患者列（每张图自成一组）→ E4110 block，plan.ok 为 False；
3. 关闭 REQUIRE_GROUPING 时退化为 warn，仍能出方案（用于明确标注的例外场景）。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))

import config  # noqa: E402
import splitting  # noqa: E402


def make_index(n_patients: int = 120, imgs_per_patient: int = 4) -> pd.DataFrame:
    rows = []
    for p in range(n_patients):
        label = "POS" if p % 3 == 0 else "NEG"
        for k in range(imgs_per_patient):
            rows.append({"filepath": f"{label}/p{p}_{k}.png", "label": label,
                         "patient_id": f"P{p}"})
    return pd.DataFrame(rows)


def test_grouped_ok():
    idx = make_index()
    plan = splitting.plan_splits(idx)
    assert plan.strategy == "group_stratified", plan.strategy
    assert plan.group_col == "patient_id"
    folds = {f: set(idx.loc[plan.splits[f], "patient_id"]) for f in splitting.FOLDS}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        assert not folds[a] & folds[b], f"{a}/{b} 患者重叠"
    assert plan.ok, [i.as_dict() for i in plan.issues]
    print("OK 分组切分：患者零交集", plan.counts)


def test_ungrouped_blocks():
    idx = make_index()
    idx["patient_id"] = [f"u{i}" for i in range(len(idx))]     # 每张图独立，等于没有患者信息
    plan = splitting.plan_splits(idx)
    codes = [i.code for i in plan.issues]
    assert "E4110" in codes, f"应有 E4110，实际 {codes}"
    assert not plan.ok, "无患者标识必须阻断"
    print("OK 无患者标识 → E4110 阻断（策略回退为", plan.strategy, "）")


def test_switch_off():
    idx = make_index()
    idx["patient_id"] = [f"u{i}" for i in range(len(idx))]
    old = config.REQUIRE_GROUPING
    config.REQUIRE_GROUPING = False
    try:
        plan = splitting.plan_splits(idx)
    finally:
        config.REQUIRE_GROUPING = old
    codes = [i.code for i in plan.issues]
    assert "W4109" in codes and plan.ok, codes
    print("OK 关闭开关后退化为 W4109 警告")


if __name__ == "__main__":
    test_grouped_ok()
    test_ungrouped_blocks()
    test_switch_off()
    print("全部通过")
