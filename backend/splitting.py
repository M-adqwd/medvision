"""切分层（G2）：按患者分组 + 类别分层，切完必须自证无泄漏。

为什么不是「随机切」：
医学影像里同一患者常有多次检查/多个体位。随机切会让同一患者的片子同时出现在
训练和测试里，模型记住的是这个人的解剖特征，指标虚高。CXR 数据集 11712 张里
去重后 5824 张、3117 个患者，平均每人 1.87 张——不按患者隔离，泄漏是必然的。

为什么不是「纯分层」：
纯分层按图片切，患者照样跨折。必须先把「患者」当最小不可分单元，再在患者层面
做类别分层，才能同时满足「无泄漏」和「每折类别比例接近总体」。
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

import config

FOLDS = ("train", "val", "test")

# 能当分组键的列名（不同数据集叫法不同）
GROUP_MARKERS = ("patient_id", "patient", "patientid", "subject_id", "subject",
                 "case_id", "case", "study_id", "person_id")


def detect_group_col(df: pd.DataFrame) -> str | None:
    """找患者/病例列。找不到就返回 None（退化为按图片分层）。"""
    lower = {str(c).strip().lower(): c for c in df.columns}
    for m in GROUP_MARKERS:
        if m in lower:
            col = lower[m]
            if df[col].nunique() < len(df):      # 全unique说明这列就是文件名，没意义
                return col
    return None


@dataclass
class Issue:
    code: str
    level: str          # block | warn | info
    message: str
    hint: str = ""

    def as_dict(self) -> dict:
        return {"code": self.code, "level": self.level,
                "message": self.message, "hint": self.hint}


@dataclass
class SplitPlan:
    strategy: str
    splits: dict[str, np.ndarray]
    classes: list[str]
    fracs: dict[str, float]
    group_col: str | None = None
    counts: dict[str, int] = field(default_factory=dict)
    per_class: dict[str, dict[str, int]] = field(default_factory=dict)
    issues: list[Issue] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def status(self) -> str:
        if any(i.level == "block" for i in self.issues):
            return "blocked"
        if any(i.level == "warn" for i in self.issues):
            return "warn"
        return "pass"

    @property
    def ok(self) -> bool:
        return self.status != "blocked"

    def index_hash(self) -> str:
        h = hashlib.sha256()
        for f in FOLDS:
            h.update(np.sort(self.splits[f]).tobytes())
        return h.hexdigest()[:16]

    def as_dict(self, with_index: bool = False) -> dict:
        out = {
            "strategy": self.strategy,
            "group_col": self.group_col,
            "fracs": self.fracs,
            "counts": self.counts,
            "per_class": self.per_class,
            "index_hash": self.index_hash(),
            "gate": {"status": self.status,
                     "issues": [i.as_dict() for i in self.issues]},
            "notes": self.notes,
        }
        if with_index:
            out["indices"] = {f: self.splits[f].tolist() for f in FOLDS}
        return out


def _per_class_dict(labels: np.ndarray, splits: dict[str, np.ndarray],
                    classes: list[str]) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for f in FOLDS:
        idx = splits[f]
        if len(idx) == 0:
            out[f] = {c: 0 for c in classes}
            continue
        vals, cnts = np.unique(labels[idx], return_counts=True)
        m = {str(v): int(n) for v, n in zip(vals, cnts)}
        out[f] = {c: m.get(c, 0) for c in classes}
    return out


def _allocate(n: int, fracs: dict[str, float]) -> dict[str, int]:
    """把 n 个不可分单元分配到三折，保证每折至少 1 个（n>=3 时）。"""
    if n <= 0:
        return {f: 0 for f in FOLDS}
    if n < 3:
        # 太少，全给 train（校验会报 block）
        return {"train": n, "val": 0, "test": 0}
    raw = {f: n * fracs[f] for f in FOLDS}
    alloc = {f: int(np.floor(raw[f])) for f in FOLDS}
    alloc["train"] = max(alloc["train"], 1)
    for f in ("val", "test"):
        alloc[f] = max(alloc[f], 1)
    # 余数按小数部分从大到小补齐
    rest = n - sum(alloc.values())
    order = sorted(FOLDS, key=lambda f: -(raw[f] - np.floor(raw[f])))
    i = 0
    while rest > 0:
        alloc[order[i % 3]] += 1
        rest -= 1
        i += 1
    while rest < 0:                     # 地板+下限可能超出
        f = max(FOLDS, key=lambda k: alloc[k])
        if alloc[f] <= 1:
            break
        alloc[f] -= 1
        rest += 1
    return alloc


def _split_by_groups(df: pd.DataFrame, labels: np.ndarray, groups: np.ndarray,
                     classes: list[str], fracs: dict[str, float],
                     seed: int) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """患者级分层切分：每个患者整组进同一折。"""
    rng = np.random.default_rng(seed)
    gdf = pd.DataFrame({"g": groups, "y": labels})
    # 每个患者的主标签。注意必须取众数的"值"（mode），
    # value_counts().iat[0] 拿到的是计数而不是标签，会把所有患者标成同一个数字。
    primary = gdf.groupby("g")["y"].agg(lambda s: s.mode().iat[0] if len(s) else "")
    assign: dict[str, str] = {}

    for c in classes:
        gs = np.array([g for g, lab in primary.items() if lab == c], dtype=object)
        if len(gs) == 0:
            continue
        rng.shuffle(gs)
        alloc = _allocate(len(gs), fracs)
        pos = 0
        for f in FOLDS:
            for g in gs[pos:pos + alloc[f]]:
                assign[str(g)] = f
            pos += alloc[f]

    # 主标签不在 classes 里的患者（脏标签）丢给 train，校验时会报出来
    for g, lab in primary.items():
        if str(g) not in assign:
            assign[str(g)] = "train"

    splits = {f: np.where(np.isin(groups, [g for g, ff in assign.items() if ff == f]))[0]
              for f in FOLDS}
    return splits, assign


def _split_stratified(labels: np.ndarray, classes: list[str],
                      fracs: dict[str, float], seed: int) -> dict[str, np.ndarray]:
    """按图片分层（无患者信息时的退化方案）。"""
    rng = np.random.default_rng(seed)
    parts: dict[str, list[np.ndarray]] = {f: [] for f in FOLDS}
    for c in classes:
        idx = np.where(labels == c)[0]
        rng.shuffle(idx)
        alloc = _allocate(len(idx), fracs)
        pos = 0
        for f in FOLDS:
            parts[f].append(idx[pos:pos + alloc[f]])
            pos += alloc[f]
    return {f: np.sort(np.concatenate(parts[f])) if parts[f] else np.array([], dtype=int)
            for f in FOLDS}


def validate(labels: np.ndarray, splits: dict[str, np.ndarray], classes: list[str],
             groups: np.ndarray | None, min_train: int, min_test: int) -> list[Issue]:
    """切分自证：索引合法性、患者隔离、类别覆盖、分布偏移。"""
    issues: list[Issue] = []
    n = len(labels)

    sets = {f: set(splits[f].tolist()) for f in FOLDS}
    for a in FOLDS:
        for b in FOLDS:
            if a < b:
                inter = sets[a] & sets[b]
                if inter:
                    issues.append(Issue("E4101", "block",
                                        f"{a} 与 {b} 有 {len(inter)} 条样本重复",
                                        "切分索引重叠，属于实现错误，需重新切分"))

    union = sets["train"] | sets["val"] | sets["test"]
    if len(union) != n:
        issues.append(Issue("E4102", "block",
                            f"三折并集 {len(union)} 条，与总数 {n} 条不一致",
                            "有样本未进入任何一折，重新切分"))

    for f in FOLDS:
        if len(splits[f]) == 0:
            issues.append(Issue("E4103", "block", f"{f} 折为空",
                                "数据量不足或切分参数错误"))

    if groups is not None:
        for a, b in (("train", "test"), ("train", "val"), ("val", "test")):
            ga = set(groups[splits[a]].tolist())
            gb = set(groups[splits[b]].tolist())
            shared = ga & gb
            if shared:
                issues.append(Issue(
                    "E4104", "block",
                    f"{a}/{b} 之间有 {len(shared)} 个患者重叠（示例：{sorted(shared)[:3]}）",
                    "同一患者的样本必须整体落在同一折，否则指标虚高"))

    # 类别覆盖
    for c in classes:
        tr = int((labels[splits["train"]] == c).sum())
        te = int((labels[splits["test"]] == c).sum())
        va = int((labels[splits["val"]] == c).sum())
        if tr == 0:
            issues.append(Issue("E4105", "block", f"类别 {c} 在训练集中为 0",
                                "该类别无法学习，合并类别或补充数据"))
        elif tr < min_train:
            issues.append(Issue("W4105", "warn",
                                f"类别 {c} 训练样本仅 {tr} 条（建议 ≥{min_train}）",
                                "样本偏少，该类指标波动大"))
        if te == 0:
            issues.append(Issue("E4106", "block", f"类别 {c} 在测试集中为 0",
                                "该类别指标无法计算，调整切分比例或补充数据"))
        elif te < min_test:
            issues.append(Issue("W4106", "warn",
                                f"类别 {c} 测试样本仅 {te} 条（建议 ≥{min_test}）",
                                "样本偏少，该类的召回率置信区间会很宽"))
        if va == 0:
            issues.append(Issue("W4107", "warn", f"类别 {c} 在验证集中为 0",
                                "阈值/早停选择会缺少该类参考"))

    # 分布偏移：每折最大类占比与全集之差
    overall = pd.Series(labels).value_counts(normalize=True)
    for f in FOLDS:
        if len(splits[f]) == 0:
            continue
        d = pd.Series(labels[splits[f]]).value_counts(normalize=True)
        drift = float((d - overall).abs().max())
        if drift > 0.10:
            issues.append(Issue("W4108", "warn",
                                f"{f} 折类别分布偏离全集 {drift:.1%}",
                                "分层切分后仍偏移，检查是否存在极端不平衡的稀有类"))
    return issues


def plan_splits(index: pd.DataFrame, label_col: str = "label",
                classes: list[str] | None = None,
                fracs: dict[str, float] | None = None,
                group_col: str | None = None,
                seed: int = 42,
                min_train: int | None = None,
                min_test: int | None = None) -> SplitPlan:
    """生成切分方案。不落库，纯计算，便于预览与单测。"""
    if label_col not in index.columns:
        raise ValueError(f"索引里没有标签列 {label_col}")
    fracs = dict(fracs or config.SPLIT_FRACS)
    labels = index[label_col].astype(str).to_numpy()
    classes = list(classes or sorted(pd.unique(labels).tolist()))
    cls = [c for c in classes if c in set(labels.tolist())]

    gcol = group_col or detect_group_col(index)
    groups = index[gcol].astype(str).to_numpy() if gcol else None

    notes: list[str] = []
    if gcol:
        strategy = "group_stratified"
        splits, _ = _split_by_groups(index, labels, groups, cls, fracs, seed)
        notes.append(f"按 {gcol} 分组切分：{index[gcol].nunique()} 个患者整组进入同一折")
    else:
        strategy = "stratified"
        splits = _split_stratified(labels, cls, fracs, seed)
        notes.append("未识别到患者/病例列，按图片分层切分（存在同一患者跨折的风险）")

    min_train = min_train if min_train is not None else max(10, len(cls) * 8)
    min_test = min_test if min_test is not None else config.MIN_TEST_PER_CLASS

    issues = validate(labels, splits, cls, groups, min_train, min_test)
    if not gcol:
        # 无患者列：是否阻断由配置决定。默认阻断——宁可停下来补 manifest，
        # 也不要交出一个"患者跨折、指标虚高"的切分。
        level = "block" if getattr(config, "REQUIRE_GROUPING", True) else "warn"
        issues.append(Issue("E4110" if level == "block" else "W4109", level,
                            "没有患者/病例列，无法保证同一患者不跨折",
                            "提供 manifest.csv（列：filepath,label,patient_id）后重新登记"))

    counts = {f: int(len(splits[f])) for f in FOLDS}
    total = max(sum(counts.values()), 1)
    for f in FOLDS:
        actual = counts[f] / total
        if abs(actual - fracs[f]) > 0.06:
            notes.append(f"实际占比 {f}={actual:.1%}（目标 {fracs[f]:.0%}），"
                         f"因按患者整组分配，比例会有偏差")

    return SplitPlan(strategy=strategy, splits=splits, classes=cls, fracs=fracs,
                     group_col=gcol, counts=counts,
                     per_class=_per_class_dict(labels, splits, cls),
                     issues=issues, notes=notes)


def plan_from_dataset(ds: dict, **kw) -> SplitPlan:
    """从数据集记录直接算切分方案。"""
    import imaging

    index = imaging.load_index(ds)
    prof = ds.get("profile") or {}
    # 剔除画像阶段判为损坏的文件
    bad = set(prof.get("corrupt_samples") or [])
    if bad:
        index = index[~index["filepath"].isin(bad)].reset_index(drop=True)
    classes = list((ds.get("class_counts") or {}).keys()) or None
    return plan_splits(index, classes=classes, **kw)


def apply_plan(ds: dict, plan: SplitPlan) -> dict:
    """把方案写进 splits 表，索引与哈希一并留档，训练时据此还原。"""
    import db

    data = plan.as_dict(with_index=True)
    rec = db.insert_split({
        "dataset_id": ds["id"],
        "strategy": plan.strategy,
        "fracs": plan.fracs,
        "counts": plan.counts,
        "per_class": plan.per_class,
        "group_col": plan.group_col,
        "index_hash": data["index_hash"],
        "indices": data["indices"],
        "gate": data["gate"],
    })
    db.audit("system", "split.apply", "dataset", ds["id"],
             {"split_id": rec["id"], "hash": data["index_hash"],
              "counts": plan.counts, "status": plan.status})
    return rec
