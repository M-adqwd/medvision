"""分块并行下载 Kaggle 数据集。

单连接经代理只有 ~100KB/s，但每连接限速而非总量限速，
所以按 Range 切成 N 段并行拉，聚合带宽可以到 5-8 倍。
每段独立重试，任何一段 stall 只影响该段，整体可续。
"""
from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path

import requests

PROXY = os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy")
BASE = "https://www.kaggle.com/api/v1/datasets/download/{slug}"
UA = {"User-Agent": "curl/8.5.0", "Accept": "*/*"}
THREADS = 8


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def probe(slug: str) -> tuple[str, int] | None:
    """取最终 CDN 地址与总字节数。"""
    url = BASE.format(slug=slug)
    for _ in range(10):
        try:
            r = requests.get(url, headers={**UA, "Range": "bytes=0-0"},
                             stream=True, timeout=(15, 40), allow_redirects=True)
            if r.status_code in (200, 206):
                cr = r.headers.get("Content-Range")
                if r.status_code == 206 and cr and "/" in cr:
                    total = int(cr.split("/")[1])
                else:
                    total = int(r.headers.get("Content-Length") or 0)
                final = r.url
                r.close()
                if total > 0:
                    return final, total
            r.close()
        except Exception as e:  # noqa: BLE001
            log(f"探测失败 {type(e).__name__}")
        time.sleep(4)
    return None


def fetch_range(url: str, out: Path, start: int, end: int, idx: int) -> bool:
    """下载 [start, end] 闭区间，写入文件对应偏移。"""
    pos = start
    guard = 0
    while pos <= end:
        guard += 1
        if guard > 200:
            return False
        try:
            r = requests.get(url, headers={**UA, "Range": f"bytes={pos}-{end}"},
                             stream=True, timeout=(15, 45), allow_redirects=True)
            if r.status_code not in (200, 206):
                raise RuntimeError(f"HTTP {r.status_code}")
            with open(out, "r+b") as f:
                f.seek(pos)
                for chunk in r.iter_content(1 << 16):
                    if not chunk:
                        continue
                    f.write(chunk)
                    pos += len(chunk)
            r.close()
        except Exception:  # noqa: BLE001
            time.sleep(2)
    return True


def download(slug: str, out: Path) -> bool:
    p = probe(slug)
    if not p:
        log(f"{slug} 探测失败")
        return False
    url, total = p
    if out.exists() and out.stat().st_size == total:
        log(f"{out.name} 已存在且大小一致 {total / 1e6:.0f}MB")
        return True
    log(f"{out.name} 共 {total / 1e6:.0f}MB，{THREADS} 线程分块")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as f:
        f.truncate(total)

    step = total // THREADS
    spans = []
    for i in range(THREADS):
        s = i * step
        e = total - 1 if i == THREADS - 1 else (i + 1) * step - 1
        spans.append((s, e))

    t0 = time.time()
    ok = [False] * THREADS
    done_bytes = [0] * THREADS

    def run(i: int, s: int, e: int) -> None:
        ok[i] = fetch_range(url, out, s, e, i)
        done_bytes[i] = e - s + 1

    ths = [threading.Thread(target=run, args=(i, s, e), daemon=True)
           for i, (s, e) in enumerate(spans)]
    for t in ths:
        t.start()

    while any(t.is_alive() for t in ths):
        time.sleep(15)
        cur = out.stat().st_size if out.exists() else 0
        el = time.time() - t0
        speed = cur / max(el, 1) / 1024
        log(f"{out.name} {cur / 1e6:.1f}MB / {total / 1e6:.0f}MB "
            f"({cur / total:.0%}) {speed:.0f}KB/s 预计剩余 "
            f"{(total - cur) / max(speed * 1024, 1) / 60:.0f}min")
    for t in ths:
        t.join()

    size = out.stat().st_size
    if size == total:
        log(f"{out.name} 完成 {size / 1e6:.0f}MB，用时 {(time.time() - t0) / 60:.1f}min")
        return True
    log(f"{out.name} 不完整 {size / 1e6:.0f}/{total / 1e6:.0f}MB")
    return False


TARGETS = {
    # 键 = 本地名，值 = (kaggle slug, 是否有患者/病灶级标识)
    "aptos_dr": "sovitrath/diabetic-retinopathy-224x224-2019-data",
    "ham10000": "kmader/skin-cancer-mnist-ham10000",
    "odir5k": "andrewmvd/ocular-disease-recognition-odir5k",
    "brain_mri": "masoudnickparvar/brain-tumor-mri-dataset",
}

if __name__ == "__main__":
    dest = Path(__file__).resolve().parent.parent / "data" / "imports"
    names = sys.argv[1:] or list(TARGETS)
    for n in names:
        if n not in TARGETS:
            log(f"未知目标 {n}")
            continue
        download(TARGETS[n], dest / f"{n}.zip")
