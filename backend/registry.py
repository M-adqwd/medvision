"""模型仓库：加载、推理、bundle 导出、模型卡、发布门。

发布门不是形式主义。它拦的是三种真实事故：
1. 指标没过线就上线（模型还不如全判一类）；
2. 没有独立测试集，报的是验证集数字；
3. 阳性召回不达标——在肺炎/肿瘤场景里，这意味着漏诊。
"""
from __future__ import annotations

import io
import json
import shutil
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

import config
import db
import evaluate as ev
import trainer


# ---------------- 加载与推理 ----------------
def load_weights(mid: str) -> tuple[dict, Path]:
    m = db.get_model(mid)
    if not m:
        raise ValueError("模型不存在")
    run = db.get_run(m["run_id"]) or {}
    wp = run.get("model_path")
    if not wp or not Path(wp).exists():
        raise FileNotFoundError(f"权重文件缺失：{wp}")
    ckpt = torch.load(wp, map_location="cpu", weights_only=False)
    return ckpt, Path(wp)


_CACHE: dict[str, tuple] = {}


def get_model(mid: str):
    """加载并缓存（进程内），避免每次推理都读盘。"""
    if mid in _CACHE:
        return _CACHE[mid]
    ckpt, _ = load_weights(mid)
    model = trainer.build_model(ckpt["backbone"], len(ckpt["classes"]), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    _CACHE[mid] = (model, ckpt)
    return model, ckpt


def preprocess(img: Image.Image, ckpt: dict) -> torch.Tensor:
    size = int(ckpt.get("img_size", 224))
    im = ImageOps.exif_transpose(img).convert("RGB")
    w, h = im.size
    scale = size / min(w, h)
    im = im.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.BICUBIC)
    left = max(0, (im.width - size) // 2)
    top = max(0, (im.height - size) // 2)
    im = im.crop((left, top, left + min(size, im.width), top + min(size, im.height)))
    arr = np.asarray(im, dtype=np.float32) / 255.0
    mean = np.array(ckpt.get("mean", (0.485, 0.456, 0.406)), dtype=np.float32)
    std = np.array(ckpt.get("std", (0.229, 0.224, 0.225)), dtype=np.float32)
    arr = (arr - mean) / std
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)


@torch.no_grad()
def predict_bytes(mid: str, raw: bytes) -> dict:
    model, ckpt = get_model(mid)
    img = Image.open(io.BytesIO(raw))
    x = preprocess(img, ckpt)
    t0 = time.time()
    probs = torch.softmax(model(x), dim=1)[0].numpy()
    classes = ckpt["classes"]
    order = np.argsort(-probs)
    m = db.get_model(mid) or {}
    thr = ((m.get("metrics") or {}).get("test") or {}).get("threshold") or {}
    used_thr = thr.get("threshold")

    top = [{"class": classes[i], "prob": round(float(probs[i]), 4)} for i in order]
    out = {
        "model_id": mid,
        "model_name": m.get("name"),
        "predicted": classes[int(order[0])],
        "confidence": round(float(probs[order[0]]), 4),
        "probabilities": top,
        "threshold": used_thr,
        "latency_ms": round((time.time() - t0) * 1000, 1),
        "image_size": list(img.size),
    }
    if len(classes) == 2 and used_thr:
        out["decision_at_threshold"] = classes[1] if probs[1] >= used_thr else classes[0]
    return out


# ---------------- 模型卡 ----------------
def model_card(mid: str) -> str:
    m = db.get_model(mid)
    if not m:
        raise ValueError("模型不存在")
    run = db.get_run(m["run_id"]) or {}
    ds = db.get_dataset(m.get("dataset_id") or run.get("dataset_id") or "") or {}
    sp = db.get_split(run["split_id"]) if run.get("split_id") else None
    met = (m.get("metrics") or {}).get("test") or {}
    prof = ds.get("profile") or {}
    cfg = (run.get("config") or {})
    base = met.get("baseline") or {}
    gain = met.get("gain") or {}
    pc = met.get("per_class") or []

    def row(c):
        return (f"| {c['class']} | {c['precision']:.3f} | {c['recall']:.3f} | "
                f"{c['f1']:.3f} | {c['support']} |")

    lines = [
        f"# 模型卡 · {m.get('name')}",
        "",
        f"- 模型 ID：`{mid}`　版本：v{m.get('version')}　阶段：**{m.get('stage')}**",
        f"- 训练时间：{run.get('finished_at') or run.get('started_at') or '-'}",
        f"- 任务类型：{m.get('task')}　架构：{cfg.get('backbone')}　输入尺寸：{cfg.get('img_size')}px",
        "",
        "## 1. 用途",
        f"基于{ds.get('modality') or '医学影像'}的辅助判读，输出 {len(met.get('classes') or [])} 类的概率分布。",
        "**仅作为辅助参考，不能替代医师诊断。**",
        "",
        "## 2. 训练数据",
        f"- 数据集：{ds.get('name')}（`{ds.get('id')}`）",
        f"- 有效样本：{prof.get('n_samples')} 张；类别分布：{json.dumps(prof.get('class_counts') or {}, ensure_ascii=False)}",
        f"- 患者数：{prof.get('n_patients')}；失衡比：{prof.get('imbalance_ratio')}:1",
        f"- 原始分辨率中位短边：{prof.get('median_side')}px",
        "",
        "## 3. 数据切分",
    ]
    if sp:
        lines += [
            f"- 策略：{sp.get('strategy')}（分组列 `{sp.get('group_col') or '无'}`）",
            f"- 样本数：{json.dumps(sp.get('counts') or {}, ensure_ascii=False)}",
            f"- 索引哈希：`{sp.get('index_hash')}`（保证可复现同一份切分）",
        ]
    else:
        lines.append("- 切分记录缺失")
    lines += [
        "",
        "## 4. 性能",
        f"- 独立测试集样本数：{met.get('n')}",
        f"- **准确率 {met.get('accuracy')}**（多数类基线 {base.get('accuracy')}，增益 {gain.get('accuracy'):+.4f}）"
        if gain.get("accuracy") is not None else "",
        f"- **macro-F1 {met.get('macro_f1')}**（基线 {base.get('macro_f1')}，增益 {gain.get('macro_f1'):+.4f}）"
        if gain.get("macro_f1") is not None else "",
        f"- AUC：{met.get('auc')}　balanced accuracy：{met.get('balanced_accuracy')}",
        "",
        "| 类别 | precision | recall | F1 | 支持样本 |",
        "|---|---|---|---|---|",
    ] + [row(c) for c in pc] + [
        "",
        "## 5. 已知局限",
    ]
    small = [c["class"] for c in pc if c["support"] < 20]
    if small:
        lines.append(f"- 以下类别测试样本少于 20，指标置信区间宽：{small}")
    if prof.get("imbalance_ratio") and prof["imbalance_ratio"] >= 2:
        lines.append(f"- 类别失衡 {prof['imbalance_ratio']}:1，少数类表现需单独复核")
    lines += [
        "- 单中心数据，跨设备/跨人群泛化能力未验证",
        "- 输入为二维图像，不含临床信息（病史、化验）",
        "",
        "## 6. 禁止用途",
        "- 不得作为独立诊断依据；不得用于未经审批的临床决策",
        "- 不得在超出训练分布的人群（如儿童、其他设备厂商）上直接使用",
        "",
        f"*生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}*",
    ]
    return "\n".join([x for x in lines if x is not None])


# ---------------- bundle ----------------
def build_bundle(mid: str) -> dict:
    """打包成可独立部署的 zip：权重 + 预处理参数 + 标签 + 指标 + 模型卡。"""
    ckpt, wp = load_weights(mid)
    m = db.get_model(mid)
    run = db.get_run(m["run_id"]) or {}
    out_dir = config.RUNS_DIR / "bundles"
    out_dir.mkdir(parents=True, exist_ok=True)
    zpath = out_dir / f"{mid}_v{m.get('version') or 1}.zip"

    manifest = {
        "model_id": mid,
        "name": m.get("name"),
        "version": m.get("version"),
        "task": m.get("task"),
        "backbone": ckpt.get("backbone"),
        "img_size": ckpt.get("img_size"),
        "cache_size": ckpt.get("cache_size"),
        "classes": ckpt.get("classes"),
        "mean": ckpt.get("mean"),
        "std": ckpt.get("std"),
        "dataset_id": ckpt.get("dataset_id"),
        "split_hash": ckpt.get("split_hash"),
        "trained_at": ckpt.get("trained_at"),
        "metrics": (m.get("metrics") or {}).get("test"),
        "config": run.get("config"),
        "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(wp, "weights.pt")
        z.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))
        z.writestr("labels.json", json.dumps({"classes": ckpt.get("classes")}, ensure_ascii=False, indent=2))
        z.writestr("metrics.json", json.dumps(manifest.get("metrics") or {}, ensure_ascii=False, indent=2))
        z.writestr("model_card.md", model_card(mid))
        z.writestr("README.md",
                   "加载方式：\n"
                   "1) torch.load('weights.pt', map_location='cpu')\n"
                   "2) 按 manifest.json 的 backbone 构建模型并 load_state_dict\n"
                   "3) 按 img_size 等比缩放 + 中心裁剪，再按 mean/std 归一化\n"
                   "4) softmax 后按 labels.json 的 classes 顺序取概率\n")
    db.update_model(mid, bundle_path=str(zpath))
    return {"zip": str(zpath), "size_mb": round(zpath.stat().st_size / 1048576, 2),
            "manifest": manifest}


# ---------------- 发布门 ----------------
def release(mid: str, force: bool = False) -> dict:
    m = db.get_model(mid)
    if not m:
        raise ValueError("模型不存在")
    run = db.get_run(m["run_id"]) or {}
    met = (m.get("metrics") or {}).get("test") or {}
    task = m.get("task") or "image_classification"
    checks, blocks, warns = [], [], []

    if not met:
        blocks.append({"code": "E6101", "message": "没有评估结果，无法发布",
                       "hint": "先完成一次训练并在测试集上评估"})
    else:
        floors = config.RELEASE_FLOOR.get(task, {})
        v = ev.verdict(met, task, floors,
                       config.RECALL_FLOOR if met.get("n") and len(met.get("classes") or []) == 2 else None)
        checks = v["checks"]
        for c in checks:
            if not c["pass"]:
                blocks.append({
                    "code": "E6102",
                    "message": f"{c['metric']} = {c['value']}，未达发布下限 {c['floor']}",
                    "hint": "提升数据质量或训练轮次后重训；不达标不允许进入生产"})
        split = db.get_split(run["split_id"]) if run.get("split_id") else None
        if not split:
            blocks.append({"code": "E6103", "message": "缺少切分记录，测试集独立性无法证明",
                           "hint": "重新走一次切分确认"})
        elif (split.get("gate") or {}).get("status") == "blocked":
            blocks.append({"code": "E6104", "message": "切分方案未通过门禁（可能存在患者跨折）",
                           "hint": "修正切分后再训练"})
        if met.get("n", 0) < 50:
            warns.append({"code": "W6105", "message": f"测试集仅 {met.get('n')} 条，指标置信度低"})

    passed = not blocks
    if passed and not force:
        try:
            info = build_bundle(mid)
            checks.append({"metric": "bundle", "value": f"{info['size_mb']}MB", "pass": True})
        except Exception as e:  # noqa: BLE001
            blocks.append({"code": "E6106", "message": f"模型包生成失败：{e}",
                           "hint": "检查权重文件是否可读"})
            passed = False

    if passed:
        db.update_model(mid, stage="production")
        db.audit("system", "model.release", "model", mid, {"checks": checks})
    elif not force:
        db.update_model(mid, stage="rejected")
        db.audit("system", "model.reject", "model", mid, {"blocks": blocks})

    return {"pass": passed, "model_id": mid,
            "stage": "production" if passed else "rejected",
            "checks": checks, "blocks": blocks, "warns": warns}


def retire(mid: str, replacement: str | None = None) -> dict:
    m = db.get_model(mid)
    if not m:
        raise ValueError("模型不存在")
    if (m.get("stage") or "") == "production" and not replacement:
        prod = [x for x in db.list_models() if x.get("stage") == "production" and x["id"] != mid]
        if not prod:
            return {"pass": False, "blocks": [{
                "code": "E6201", "message": "这是唯一在役模型，退役后服务将不可用",
                "hint": "先发布替代模型，或用 replacement 指定替代模型"}]}
    db.update_model(mid, stage="archived")
    db.audit("system", "model.retire", "model", mid, {"replacement": replacement})
    return {"pass": True, "model_id": mid, "stage": "archived"}


def smoke(mid: str) -> dict:
    """用一条真实样本自检：能加载、输出维度对、概率和为 1。"""
    m = db.get_model(mid)
    run = db.get_run(m["run_id"]) or {}
    ds = db.get_dataset(m.get("dataset_id") or "") or {}
    res = {"model_id": mid, "checks": []}
    try:
        model, ckpt = get_model(mid)
        res["checks"].append({"name": "加载权重", "pass": True,
                              "detail": f"{ckpt.get('backbone')} / {len(ckpt.get('classes') or [])} 类"})
    except Exception as e:  # noqa: BLE001
        res["checks"].append({"name": "加载权重", "pass": False, "detail": str(e)})
        return res

    try:
        import imaging
        index = imaging.load_index(ds)
        rel = index["filepath"].iloc[0]
        raw = (Path(ds["image_root"]) / rel).read_bytes()
        p = predict_bytes(mid, raw)
        ok_sum = abs(sum(x["prob"] for x in p["probabilities"]) - 1.0) < 1e-3
        res["checks"].append({"name": "推理", "pass": ok_sum,
                              "detail": f"{rel} → {p['predicted']} {p['confidence']:.3f}"})
        res["sample"] = p
    except Exception as e:  # noqa: BLE001
        res["checks"].append({"name": "推理", "pass": False, "detail": str(e)})
    res["pass"] = all(c["pass"] for c in res["checks"])
    return res
