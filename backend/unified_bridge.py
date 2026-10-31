"""unified 契约 ↔ 平台的适配桥。

职责：
1. start_build：后台线程跑 unified.build_unified（九道工序），job 状态可轮询
2. list_unified：扫描 data/unified/ 产出清单与画像摘要
3. import_to_platform：把一份 unified 产物适配注册成平台的
   dataset（索引=manifest）+ split（indices=split.csv），训练/评估/发布全链路零改动复用
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

import config
import db

UNIFIED_ROOT = Path(config.DATA_DIR) / "unified"

_jobs: dict[str, dict] = {}
_jobs_lock = threading.Lock()


# ---------------- 构建 job ----------------
def start_build(name: str, kind: str, path: str, modality: str = "xray",
                route: str = "full", workers: int = 4, seed: int = 42) -> dict:
    """在后台线程执行 build_unified，返回 job 句柄。"""
    import unified

    out_dir = UNIFIED_ROOT / name
    if out_dir.exists():
        raise ValueError(f"同名 unified 数据集已存在：{out_dir}")
    jid = db.new_id("uj")
    job = {"id": jid, "name": name, "status": "running", "log": [],
           "started_at": db.now(), "error": None}
    with _jobs_lock:
        _jobs[jid] = job

    def run():
        try:
            unified.log = _make_logger(job)  # type: ignore[attr-defined]
            unified.build_unified(name, kind, path, modality=modality,
                                  route=route, workers=workers, seed=seed,
                                  out_root=str(UNIFIED_ROOT))
            job["status"] = "done"
            job["log"].append(f"[完成] {UNIFIED_ROOT / name}")
        except unified.UnifyError as e:
            job["status"] = "failed"
            job["error"] = {"code": e.code, "message": e.message, "hint": e.hint}
            job["log"].append(f"[阻断] {e.code}: {e.message}")
        except Exception as e:  # noqa: BLE001
            job["status"] = "failed"
            job["error"] = {"code": "E1399", "message": str(e),
                            "hint": traceback.format_exc()[-800:]}
            job["log"].append(f"[失败] {type(e).__name__}: {e}")
        job["finished_at"] = db.now()

    threading.Thread(target=run, daemon=True).start()
    return {"id": jid, "status": job["status"]}


def _make_logger(job: dict):
    def log(msg: str) -> None:
        job["log"].append(f"{time.strftime('%H:%M:%S')} {msg}")
        if len(job["log"]) > 500:
            del job["log"][:100]
    return log


def job_status(jid: str) -> dict | None:
    with _jobs_lock:
        job = _jobs.get(jid)
    return dict(job) if job else None


# ---------------- 清单 ----------------
def list_unified() -> list[dict]:
    out = []
    if not UNIFIED_ROOT.exists():
        return out
    for d in sorted(UNIFIED_ROOT.iterdir()):
        if not d.is_dir():
            continue
        prof_p = d / "profile.json"
        if not prof_p.exists():
            continue
        try:
            p = json.loads(prof_p.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        out.append({
            "name": d.name,
            "route": p.get("route"),
            "modality": p.get("modality"),
            "contract_version": p.get("contract_version"),
            "n_samples": p.get("n_samples"),
            "n_classes": len(p.get("class_counts") or {}),
            "class_counts": p.get("class_counts"),
            "n_patients": p.get("n_patients"),
            "gate_status": (p.get("gate") or {}).get("status"),
            "cleaning": {k: v for k, v in (p.get("cleaning") or {}).items()
                         if k.startswith("n_")},
            "normalize": p.get("normalize"),
            "imported": _imported_dataset_id(d.name),
        })
    return out


def _imported_dataset_id(unified_name: str) -> str | None:
    rows = db._list("datasets", "source_path LIKE ?", (f"%unified%{unified_name}",), limit=1)
    return rows[0]["id"] if rows else None


def get_profile(name: str) -> dict:
    p = UNIFIED_ROOT / name / "profile.json"
    if not p.exists():
        raise FileNotFoundError(f"unified 数据集不存在：{name}")
    return json.loads(p.read_text(encoding="utf-8"))


# ---------------- 导入为平台数据集 ----------------
def import_to_platform(name: str, notes: str = "") -> dict:
    """把 unified 产物注册成平台 dataset + 固化 split，返回训练可直接使用的句柄。"""
    udir = UNIFIED_ROOT / name
    prof = get_profile(name)
    man = pd.read_csv(udir / "manifest.csv", dtype={"patient_id": str})
    sp = pd.read_csv(udir / "split.csv")
    if "split" not in sp.columns or len(sp) != len(man):
        raise ValueError("split.csv 与 manifest.csv 行数不一致，契约损坏")

    gate = prof.get("gate") or {}
    gate_codes = sorted({i.get("code") for i in gate.get("issues", []) if i.get("code")})
    did = db.new_id("ds")
    index_path = Path(config.DATA_DIR) / "datasets" / f"{did}_index.csv"
    man.to_csv(index_path, index=False)

    rec = db.insert_dataset({
        "id": did,
        "name": f"{name}（unified）",
        "task": "image_classification",
        "modality": prof.get("modality"),
        "source_path": str(udir),
        "image_root": str(udir / "images"),
        "index_path": str(index_path),
        "n_samples": prof.get("n_samples"),
        "n_classes": len(prof.get("class_counts") or {}),
        "class_counts": prof.get("class_counts"),
        "profile": prof,
        "gate_status": gate.get("status", "pending"),
        "gate_codes": gate_codes,
        "notes": notes or f"unified route={prof.get('route')} contract={prof.get('contract_version')}",
    })
    db.audit("system", "unified.import", "dataset", did,
             {"name": name, "n_samples": prof.get("n_samples"), "gate": gate.get("status")})

    # 固化切分：indices 用位置号，与 manifest 行序一致
    pos = {fp: i for i, fp in enumerate(man["filepath"].tolist())}
    indices: dict[str, list[int]] = {"train": [], "val": [], "test": []}
    missing = 0
    for fp, fold in zip(sp["filepath"], sp["split"]):
        i = pos.get(fp)
        if i is None or fold not in indices:
            missing += 1
            continue
        indices[fold].append(i)
    if missing:
        raise ValueError(f"split.csv 中有 {missing} 行无法对应 manifest，契约损坏")

    counts = {f: len(v) for f, v in indices.items()}
    per_class: dict[str, dict] = {}
    labels = man["label"].astype(str).tolist()
    for f in ("train", "val", "test"):
        per_class[f] = pd.Series([labels[i] for i in indices[f]]).value_counts().to_dict()

    h = hashlib.sha256()
    for f in ("train", "val", "test"):
        h.update(np.sort(np.asarray(indices[f], dtype=np.int64)).tobytes())
    sp_rec = db.insert_split({
        "dataset_id": did,
        "strategy": f"unified:{prof.get('route')}",
        "fracs": {f: round(counts[f] / max(len(man), 1), 4) for f in counts},
        "counts": counts,
        "per_class": per_class,
        "group_col": "patient_id",
        "index_hash": h.hexdigest()[:16],
        "indices": indices,
        "gate": {"status": "pass" if gate.get("status") == "pass" else "blocked",
                 "issues": gate.get("issues", [])},
    })
    db.audit("system", "unified.import_split", "dataset", did,
             {"split_id": sp_rec["id"], "counts": counts})
    return {"dataset_id": did, "split_id": sp_rec["id"],
            "counts": counts, "gate": gate.get("status"),
            "patient_leak": prof.get("patient_leak_pairs")}
