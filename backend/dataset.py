"""图像缓存与 Dataset。

CPU 训练的最大瓶颈不是矩阵乘法，是 JPEG 解码。11712 张 888px 的胸片每轮
重新解码要 4 分钟以上，8 轮就白烧半小时。所以先把整库解码成固定尺寸的
uint8 数组存成 .npy，用 mmap 读取——之后每轮只做裁剪/翻转/归一化。

缓存尺寸（默认 288）略大于训练尺寸（224），留出随机裁剪的余量。
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset

import config

CACHE_SIZE = int(__import__("os").environ.get("MV_CACHE_SIZE", "288"))
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def _cache_key(index_path: str, size: int) -> str:
    p = Path(index_path)
    st = p.stat()
    raw = f"{p.name}|{st.st_size}|{int(st.st_mtime)}|{size}"
    return hashlib.sha1(raw.encode()).hexdigest()[:16]


def cache_path_for(index_path: str, size: int = CACHE_SIZE) -> Path:
    d = config.RUNS_DIR / "cache"
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{_cache_key(index_path, size)}_{size}.npy"


def build_cache(root: str | Path, rels: list[str], size: int = CACHE_SIZE,
                index_path: str | None = None, workers: int = 12,
                progress=None) -> tuple[Path, dict]:
    """解码 + 等比缩放 + 中心裁剪 → uint8 (N, size, size, 3)。

    不用多进程：PIL 解码会释放 GIL，线程池已能吃满多核，
    还能避免 Windows 上 spawn 子进程重复导入 torch 的开销。
    """
    from concurrent.futures import ThreadPoolExecutor

    root = Path(root)
    if index_path:
        out = cache_path_for(index_path, size)
        if out.exists():
            meta = {"path": str(out), "n": len(rels), "size": size, "cached": True}
            return out, meta

    n = len(rels)
    arr = np.zeros((n, size, size, 3), dtype=np.uint8)
    failed: list[str] = []
    done = [0]

    def work(i: int) -> None:
        rel = rels[i]
        try:
            with Image.open(root / rel) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")
                w, h = im.size
                scale = size / min(w, h)
                if scale < 1.0:
                    im = im.resize((max(1, round(w * scale)), max(1, round(h * scale))),
                                   Image.BILINEAR)
                else:
                    im = im.resize((max(1, round(w * scale)), max(1, round(h * scale))),
                                   Image.BICUBIC)
                left = max(0, (im.width - size) // 2)
                top = max(0, (im.height - size) // 2)
                box = (left, top, left + min(size, im.width), top + min(size, im.height))
                patch = np.asarray(im.crop(box), dtype=np.uint8)
                if patch.shape[0] != size or patch.shape[1] != size:
                    pad = np.zeros((size, size, 3), dtype=np.uint8)
                    pad[:patch.shape[0], :patch.shape[1]] = patch
                    patch = pad
                arr[i] = patch
        except Exception:  # noqa: BLE001
            failed.append(rel)      # 留黑图占位，索引仍对齐
        finally:
            done[0] += 1
            if progress and done[0] % 500 == 0:
                progress(done[0], n)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(work, range(n)))

    if index_path:
        out = cache_path_for(index_path, size)
    else:
        out = config.RUNS_DIR / "cache" / f"adhoc_{size}_{n}.npy"
        out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, arr)
    return out, {"path": str(out), "n": n, "size": size, "cached": False,
                 "failed": failed[:20], "n_failed": len(failed)}


def _train_tf(size: int):
    from torchvision.transforms import v2
    return v2.Compose([
        v2.RandomResizedCrop(size, scale=(0.78, 1.0), ratio=(0.9, 1.11), antialias=True),
        v2.RandomRotation(7, fill=0),
        v2.ColorJitter(brightness=0.15, contrast=0.15),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(MEAN, STD),
    ])


def _eval_tf(size: int):
    from torchvision.transforms import v2
    return v2.Compose([
        v2.Resize(size, antialias=True),
        v2.CenterCrop(size),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(MEAN, STD),
    ])


class ImageSet(Dataset):
    """从缓存 .npy 读图。索引与标签由切分方案给定。"""

    def __init__(self, cache_file: str | Path, indices, labels, size: int, train: bool):
        self.arr = np.load(cache_file, mmap_mode="r")
        self.indices = np.asarray(indices, dtype=np.int64)
        self.labels = np.asarray(labels, dtype=np.int64)
        self.tf = _train_tf(size) if train else _eval_tf(size)
        self.train = train

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int):
        img = self.arr[self.indices[i]]                     # HWC uint8（mmap 只读）
        # mmap 出来的数组不可写，torch 会告警；copy 一份再做变换
        t = torch.from_numpy(np.array(img, copy=True)).permute(2, 0, 1)
        return self.tf(t), int(self.labels[i])
