"""稳健下载 Kaggle 数据集：断点续传 + 重试 + zip 完整性校验。

为什么不用 curl：代理长连接会静默 stall（文件大小停住但进程不退），
所以这里用短超时的分块读 + Range 续传，任何一次 stall 都立刻重连续上。
"""
from __future__ import annotations

import os
import sys
import time
import zipfile
from pathlib import Path

import requests

DEST = Path(__file__).resolve().parent.parent / "data" / "imports"
TARGETS = {
    "brain_mri": "masoudnickparvar/brain-tumor-mri-dataset",
    "blood_cells": "paultimothymooney/blood-cells",
    "breast_us": "aryashah2k/breast-ultrasound-images-dataset",
}
URL = "https://www.kaggle.com/api/v1/datasets/download/{slug}"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def zip_ok(p: Path) -> bool:
    if not p.exists() or p.stat().st_size < 1024:
        return False
    try:
        with zipfile.ZipFile(p) as z:
            bad = z.testzip()
            return bad is None and len(z.namelist()) > 0
    except Exception:
        return False


def fetch(name: str, slug: str, attempts: int = 40) -> bool:
    out = DEST / f"{name}.zip"
    if zip_ok(out):
        log(f"{name} 已完整（{out.stat().st_size / 1e6:.0f}MB），跳过")
        return True
    url = URL.format(slug=slug)
    for i in range(1, attempts + 1):
        have = out.stat().st_size if out.exists() else 0
        # Kaggle 会按 UA 过滤脚本流量，匿名下载必须伪装成 curl
        headers = {"User-Agent": "curl/8.5.0", "Accept": "*/*"}
        if have:
            headers["Range"] = f"bytes={have}-"
        try:
            with requests.get(url, headers=headers, stream=True,
                              timeout=(15, 60), allow_redirects=True) as r:
                if r.status_code == 416:      # 已经到文件尾
                    break
                r.raise_for_status()
                total = int(r.headers.get("Content-Length") or 0) + have
                mode = "ab" if have and r.status_code == 206 else "wb"
                if mode == "wb":
                    have = 0
                with open(out, mode) as f:
                    last = time.time()
                    for chunk in r.iter_content(1 << 16):
                        if chunk:
                            f.write(chunk)
                            have += len(chunk)
                        if time.time() - last > 20:
                            last = time.time()
                            pct = f"{have / total:.0%}" if total else "?"
                            log(f"{name} {have / 1e6:.1f}MB {pct}")
        except Exception as e:  # noqa: BLE001
            log(f"{name} 第 {i} 次中断（{type(e).__name__}: {e}），已收 {have / 1e6:.1f}MB，续传")
            # 代理偶发 502，退避等待，避免把重试次数烧光
            time.sleep(min(30, 3 * i))
            continue
        if zip_ok(out):
            log(f"{name} 完成 {out.stat().st_size / 1e6:.0f}MB")
            return True
        log(f"{name} 第 {i} 次结束但 zip 不完整（{out.stat().st_size / 1e6:.1f}MB），续传")
        time.sleep(2)
    log(f"{name} 最终失败")
    return False


if __name__ == "__main__":
    os.makedirs(DEST, exist_ok=True)
    only = sys.argv[1] if len(sys.argv) > 1 else None
    ok = True
    for n, s in TARGETS.items():
        if only and n != only:
            continue
        ok = fetch(n, s) and ok
    log("全部完成" if ok else "存在失败项")
