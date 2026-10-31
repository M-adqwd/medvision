"""评估层：混淆矩阵、per-class 指标、AUC、阈值、多数类基线。

一条硬规矩：任何指标都必须同时给出「多数类基线」。
医学影像数据集常常 7:3 失衡，全判阳性也能有 70% 准确率，
只报 accuracy 会让一个什么都没学会的模型看起来"合格"。
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (balanced_accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support, roc_auc_score,
                             roc_curve)


def _safe_auc(y_true_bin: np.ndarray, scores: np.ndarray) -> float | None:
    if len(np.unique(y_true_bin)) < 2:
        return None
    try:
        return float(roc_auc_score(y_true_bin, scores))
    except ValueError:
        return None


def best_threshold(y_true_bin: np.ndarray, scores: np.ndarray) -> dict | None:
    """按 Youden J 选阈值，同时给出该阈值下的敏感度/特异度。

    医学场景关心的是「不漏诊」，所以除了 J 统计量，也给出 recall 达到 0.95
    时的阈值——那是临床上更常用的工作点。
    """
    if len(np.unique(y_true_bin)) < 2:
        return None
    fpr, tpr, thr = roc_curve(y_true_bin, scores)
    j = tpr - fpr
    k = int(np.argmax(j))
    out = {
        "threshold": round(float(thr[k]), 4),
        "sensitivity": round(float(tpr[k]), 4),
        "specificity": round(float(1 - fpr[k]), 4),
        "youden_j": round(float(j[k]), 4),
    }
    # 高召回工作点（漏诊优先）
    cand = np.where(tpr >= 0.95)[0]
    if len(cand):
        m = int(cand[0])
        out["recall95"] = {"threshold": round(float(thr[m]), 4),
                           "sensitivity": round(float(tpr[m]), 4),
                           "specificity": round(float(1 - fpr[m]), 4)}
    return out


def majority_baseline(y_true: np.ndarray, classes: list[str]) -> dict:
    """全判多数类的分数。这是任何指标必须超过的地板。"""
    vals, cnts = np.unique(y_true, return_counts=True)
    if len(vals) == 0:
        return {}
    maj = str(vals[int(np.argmax(cnts))])
    pred = np.array([maj] * len(y_true))
    return {
        "class": maj,
        "share": round(float(cnts.max() / len(y_true)), 4),
        "accuracy": round(float((pred == y_true).mean()), 4),
        "macro_f1": round(float(f1_score(y_true, pred, average="macro",
                                         labels=classes, zero_division=0)), 4),
        "balanced_accuracy": 0.5 if len(classes) == 2 else round(1 / len(classes), 4),
    }


def classification_metrics(y_true: np.ndarray, y_prob: np.ndarray,
                           classes: list[str], threshold: float | None = None) -> dict:
    """完整评估。y_prob 形状 (N, C)，行和为 1（或 sigmoid 后的多标签概率）。"""
    y_true = np.asarray(y_true).astype(str)
    y_prob = np.asarray(y_prob, dtype=float)
    n, c = y_prob.shape
    class_idx = {k: i for i, k in enumerate(classes)}

    # 阈值：二分类允许自定义；多分类用 argmax
    if c == 2 and threshold is not None:
        pos = classes[1]
        pred_idx = (y_prob[:, 1] >= threshold).astype(int)
        y_pred = np.where(pred_idx == 1, pos, classes[0])
    else:
        y_pred = np.array([classes[i] for i in y_prob.argmax(axis=1)])

    labels = list(classes)
    p, r, f, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0)

    per_class = []
    for i, cls in enumerate(labels):
        per_class.append({
            "class": cls,
            "precision": round(float(p[i]), 4),
            "recall": round(float(r[i]), 4),
            "f1": round(float(f[i]), 4),
            "support": int(sup[i]),
            "mean_prob": round(float(y_prob[y_true == cls, i].mean()), 4)
            if (y_true == cls).any() else None,
        })

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    acc = float((y_pred == y_true).mean())

    out: dict = {
        "n": int(n),
        "classes": labels,
        "accuracy": round(acc, 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro",
                                         labels=labels, zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted",
                                            labels=labels, zero_division=0)), 4),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "baseline": majority_baseline(y_true, labels),
    }

    # AUC：二分类报单一 AUC，多分类报 OVR macro
    if c == 2:
        y_bin = (y_true == labels[1]).astype(int)
        out["auc"] = _safe_auc(y_bin, y_prob[:, 1])
        out["positive_class"] = labels[1]
        th = best_threshold(y_bin, y_prob[:, 1])
        out["threshold"] = th
        if th:
            # 顺带把阈值工作点的指标算出来，避免报告里只给 0.5 的假象
            pred_t = np.where(y_prob[:, 1] >= th["threshold"], labels[1], labels[0])
            pt, rt, ft, _ = precision_recall_fscore_support(
                y_true, pred_t, labels=labels, zero_division=0)
            out["at_threshold"] = {
                "threshold": th["threshold"],
                "accuracy": round(float((pred_t == y_true).mean()), 4),
                "macro_f1": round(float(f1_score(y_true, pred_t, average="macro",
                                                 labels=labels, zero_division=0)), 4),
                "per_class": [{"class": labels[i], "precision": round(float(pt[i]), 4),
                               "recall": round(float(rt[i]), 4),
                               "f1": round(float(ft[i]), 4)} for i in range(len(labels))],
            }
    else:
        aucs = []
        for i, cls in enumerate(labels):
            y_bin = (y_true == cls).astype(int)
            a = _safe_auc(y_bin, y_prob[:, i])
            if a is not None:
                aucs.append(a)
        out["auc"] = round(float(np.mean(aucs)), 4) if aucs else None
        out["auc_type"] = "macro_ovr"

    # 增益：主指标减去基线，负数说明模型还不如全判一类
    out["gain"] = {
        "accuracy": round(acc - out["baseline"].get("accuracy", 0), 4),
        "macro_f1": round(out["macro_f1"] - out["baseline"].get("macro_f1", 0), 4),
    }
    return out


def pick_primary(metrics: dict, task: str, imbalance_ratio: float | None) -> tuple[str, float | None]:
    """按任务与失衡程度决定「看哪个数」。"""
    if task == "image_multilabel":
        return "macro_auc", metrics.get("auc")
    if imbalance_ratio and imbalance_ratio >= 2.0:
        return "macro_f1", metrics.get("macro_f1")
    return "accuracy", metrics.get("accuracy")


def verdict(metrics: dict, task: str, floors: dict[str, float],
            recall_floor: dict[str, float] | None = None) -> dict:
    """发布判定：主指标达下限 + 阳性召回达下限。"""
    checks, ok = [], True
    for k, floor in floors.items():
        val = metrics.get(k)
        passed = val is not None and float(val) >= float(floor)
        checks.append({"metric": k, "value": val, "floor": floor, "pass": passed})
        ok = ok and passed

    if recall_floor:
        # 类别名大小写与命名风格各数据集不一致（PNEUMONIA / pneumonia / Pneumonia），
        # 这里统一小写匹配，否则阈值会静默失效——那比没有阈值更危险。
        rows = {str(r["class"]).strip().lower(): r
                for r in metrics.get("per_class", [])}
        for cls, floor in recall_floor.items():
            row = rows.get(str(cls).strip().lower())
            if row:
                passed = row["recall"] >= floor
                checks.append({"metric": f"recall[{row['class']}]", "value": row["recall"],
                               "floor": floor, "pass": passed})
                ok = ok and passed

    gain_acc = (metrics.get("gain") or {}).get("accuracy", 0)
    if gain_acc <= 0:
        checks.append({"metric": "gain_vs_baseline", "value": gain_acc, "floor": 0.0,
                       "pass": False})
        ok = False
    return {"pass": ok, "checks": checks}
