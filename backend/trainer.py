"""训练内核：两阶段迁移学习 + 类别权重 + 早停 + 完整 history。

为什么是两阶段：
医学影像数据集通常只有几千张。直接全量微调 pre-trained backbone，
前几个 epoch 的大梯度会把 ImageNet 学到的边缘/纹理特征冲掉；
先冻结 backbone 只训练分类头（HEAD_LR_MULT 倍学习率），
让头先收敛到一个合理空间，再解冻全量微调，收敛更快也更稳。

为什么冻结阶段要把 BN 设成 eval：
BatchNorm 在 train 模式下会用当前 batch 的统计量并更新 running_mean/var。
backbone 冻结时若 BN 仍在 train 模式，统计量会被小 batch 带偏，
解冻后特征分布已经漂移——这是"冻结反而更差"的常见原因。
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import config
import dataset as ds_mod
import evaluate as ev


def build_model(backbone: str, n_classes: int, pretrained: bool = True) -> nn.Module:
    import torchvision.models as tvm

    if backbone not in config.BACKBONES:
        raise ValueError(f"不支持的 backbone：{backbone}")
    ctor_name, feat_dim, _ = config.BACKBONES[backbone]
    weights = "DEFAULT" if pretrained else None
    model = getattr(tvm, ctor_name)(weights=weights)

    if ctor_name.startswith("resnet"):
        model.fc = nn.Linear(model.fc.in_features, n_classes)
        head = model.fc
    elif ctor_name.startswith("mobilenet"):
        last = model.classifier[-1]
        model.classifier[-1] = nn.Linear(last.in_features, n_classes)
        head = model.classifier[-1]
    else:
        raise ValueError(backbone)
    return model


def _head_params(model: nn.Module):
    for name, p in model.named_parameters():
        if name.startswith("fc.") or name.startswith("classifier."):
            yield p


def _set_bn_eval(model: nn.Module) -> None:
    for m in model.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            m.eval()


def class_weights(labels: np.ndarray, n_classes: int) -> torch.Tensor:
    """逆频率权重，均值归一到 1，避免整体学习率被缩放。"""
    counts = np.bincount(labels, minlength=n_classes).astype(float)
    counts[counts == 0] = 1.0
    w = counts.sum() / (n_classes * counts)
    w = w / w.mean()
    return torch.tensor(w, dtype=torch.float32)


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    probs, ys = [], []
    for x, y in loader:
        x = x.to(device)
        logits = model(x)
        probs.append(torch.softmax(logits, dim=1).cpu().numpy())
        ys.append(y.numpy())
    return np.concatenate(probs), np.concatenate(ys)


def _run_epoch(model, loader, crit, opt, device, train: bool, frozen: bool,
               log_prefix: str = "") -> tuple[float, float]:
    if train:
        model.train()
        if frozen:
            _set_bn_eval(model)
    else:
        model.eval()

    total_loss, correct, n = 0.0, 0, 0
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            if train:
                opt.zero_grad(set_to_none=True)
            logits = model(x)
            loss = crit(logits, y)
            if train:
                loss.backward()
                opt.step()
            bs = y.size(0)
            total_loss += float(loss.item()) * bs
            correct += int((logits.argmax(1) == y).sum())
            n += bs
    return total_loss / max(n, 1), correct / max(n, 1)


def train(ds: dict, split: dict, cfg: dict, on_epoch=None, on_log=None) -> dict:
    """执行一次完整训练，返回产物信息（权重路径、history、测试指标）。

    cfg 关键字段：backbone, img_size, epochs, batch, lr, freeze_epochs
    """
    torch.set_num_threads(config.TORCH_THREADS)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    import imaging

    index = imaging.load_index(ds)
    root = ds["image_root"]
    classes = list((ds.get("class_counts") or {}).keys())
    classes = sorted(classes)                      # 固定顺序，避免每次跑类别顺序不同
    cls_idx = {c: i for i, c in enumerate(classes)}

    labels_all = index["label"].astype(str).map(cls_idx).to_numpy()
    if np.isnan(labels_all.astype(float)).any():
        raise ValueError("索引中存在未在 classes 里的标签")

    backbone = cfg.get("backbone", config.DEFAULT_BACKBONE)
    size = int(cfg.get("img_size", 224))
    epochs = int(cfg.get("epochs", config.DEFAULT_EPOCHS))
    batch = int(cfg.get("batch", config.DEFAULT_BATCH))
    lr = float(cfg.get("lr", config.DEFAULT_LR))
    freeze_epochs = int(cfg.get("freeze_epochs", config.FREEZE_EPOCHS))
    patience = int(cfg.get("patience", config.EARLY_STOP_PATIENCE))

    def log(msg: str) -> None:
        if on_log:
            on_log(msg)

    t_start = time.time()
    log(f"准备缓存：{len(index)} 张 → {ds_mod.CACHE_SIZE}px")
    cache_file, cmeta = ds_mod.build_cache(
        root, index["filepath"].tolist(), size=ds_mod.CACHE_SIZE,
        index_path=ds["index_path"],
        progress=lambda d, n: log(f"缓存进度 {d}/{n}"))
    log(f"缓存就绪：{cmeta['path']}（{cmeta.get('n_failed', 0)} 张解码失败）")

    idx = {f: np.asarray(split["indices"][f], dtype=np.int64) for f in ("train", "val", "test")}
    sets = {f: ds_mod.ImageSet(cache_file, idx[f], labels_all[idx[f]], size, train=(f == "train"))
            for f in idx}
    loaders = {
        "train": DataLoader(sets["train"], batch_size=batch, shuffle=True,
                            num_workers=0, drop_last=len(sets["train"]) > batch),
        "val": DataLoader(sets["val"], batch_size=batch, shuffle=False, num_workers=0),
        "test": DataLoader(sets["test"], batch_size=batch, shuffle=False, num_workers=0),
    }

    model = build_model(backbone, len(classes)).to(device)
    weights = class_weights(labels_all[idx["train"]], len(classes)).to(device)
    crit = nn.CrossEntropyLoss(weight=weights, label_smoothing=config.LABEL_SMOOTHING)

    history: list[dict] = []
    best = {"score": -1.0, "epoch": -1, "state": None}
    bad = 0

    head = list(_head_params(model))
    for epoch in range(1, epochs + 1):
        frozen = epoch <= freeze_epochs
        if frozen:
            for p in model.parameters():
                p.requires_grad = False
            for p in head:
                p.requires_grad = True
            opt = torch.optim.AdamW(head, lr=lr * config.HEAD_LR_MULT,
                                    weight_decay=config.WEIGHT_DECAY)
            sched = None
        else:
            for p in model.parameters():
                p.requires_grad = True
            # 微调阶段用低学习率（默认 1/10）：3e-4 直接解冻曾把 HAM 的 val 从
            # 0.646 砸到 0.399——预训练特征被一步破坏。可用 cfg["finetune_lr"] 覆盖。
            ft_lr = float(cfg.get("finetune_lr") or lr * config.FINETUNE_LR_MULT)
            opt = torch.optim.AdamW(model.parameters(), lr=ft_lr,
                                    weight_decay=config.WEIGHT_DECAY)
            remain = max(1, epochs - freeze_epochs)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                opt, T_max=remain, eta_min=ft_lr * 0.05)

        t0 = time.time()
        tr_loss, tr_acc = _run_epoch(model, loaders["train"], crit, opt, device, True, frozen)
        va_loss, va_acc = _run_epoch(model, loaders["val"], crit, opt, device, False, False)
        if sched:
            sched.step()

        # 验证集完整指标：早停用 macro-F1 更稳，二分类失衡时不会被多数类绑架
        probs, ys = predict(model, loaders["val"], device)
        vm = ev.classification_metrics(np.array(classes)[ys], probs, classes)
        score = vm["macro_f1"]

        rec = {
            "epoch": epoch,
            "phase": "head" if frozen else "finetune",
            "train_loss": round(tr_loss, 4),
            "train_acc": round(tr_acc, 4),
            "val_loss": round(va_loss, 4),
            "val_acc": round(va_acc, 4),
            "val_macro_f1": vm["macro_f1"],
            "val_auc": vm.get("auc"),
            "lr": round(opt.param_groups[0]["lr"], 6),
            "seconds": round(time.time() - t0, 1),
        }
        history.append(rec)
        log(f"epoch {epoch}/{epochs} [{rec['phase']}] loss {tr_loss:.3f} "
            f"train {tr_acc:.3f} val {va_acc:.3f} f1 {vm['macro_f1']:.3f} "
            f"({rec['seconds']}s)")
        if on_epoch:
            on_epoch(rec, history)

        if score > best["score"] + 1e-4:
            best = {"score": score, "epoch": epoch,
                    "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                log(f"验证集 macro-F1 连续 {patience} 轮未提升，提前停止")
                break

    if best["state"] is not None:
        model.load_state_dict(best["state"])

    test_probs, test_ys = predict(model, loaders["test"], device)
    y_true = np.array(classes)[test_ys]
    metrics = ev.classification_metrics(y_true, test_probs, classes)

    val_probs, val_ys = predict(model, loaders["val"], device)
    val_metrics = ev.classification_metrics(np.array(classes)[val_ys], val_probs, classes)

    out_dir = config.RUNS_DIR / "weights"
    out_dir.mkdir(parents=True, exist_ok=True)
    weights_path = out_dir / f"{ds['id']}_{int(time.time())}.pt"
    torch.save({
        "state_dict": model.state_dict(),
        "classes": classes,
        "backbone": backbone,
        "img_size": size,
        "cache_size": ds_mod.CACHE_SIZE,
        "mean": ds_mod.MEAN,
        "std": ds_mod.STD,
        "dataset_id": ds["id"],
        "split_hash": split.get("index_hash"),
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }, weights_path)

    total = round(time.time() - t_start, 1)
    log(f"训练完成，用时 {total}s，最优 epoch {best['epoch']}")
    return {
        "weights_path": str(weights_path),
        "history": history,
        "metrics": metrics,
        "val_metrics": val_metrics,
        "best_epoch": best["epoch"],
        "seconds": total,
        "classes": classes,
        "config": {**cfg, "backbone": backbone, "img_size": size, "epochs": epochs,
                   "batch": batch, "lr": lr, "freeze_epochs": freeze_epochs},
        "cache": cmeta,
    }
