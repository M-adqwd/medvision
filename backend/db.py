"""SQLite 持久层：数据集、切分方案、训练任务、模型、审计日志。

刻意保持薄：只做 CRUD 与 JSON 序列化，业务判定放在 imaging/splitting/trainer 里，
这样门禁逻辑可以脱离数据库单测。
"""
from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from typing import Any

import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS datasets (
    id            TEXT PRIMARY KEY,
    name          TEXT NOT NULL,
    task          TEXT NOT NULL,
    modality      TEXT,
    source_path   TEXT,                -- 原始目录或 zip
    image_root    TEXT,                -- 图像根目录（解包后）
    index_path    TEXT,                -- 索引 CSV：filepath,label,patient_id
    n_samples     INTEGER DEFAULT 0,
    n_classes     INTEGER DEFAULT 0,
    class_counts  TEXT,                -- JSON
    profile       TEXT,                -- JSON：尺寸/通道/损坏/重复/患者
    gate_status   TEXT DEFAULT 'pending',   -- pass | warn | needs_fix
    gate_codes    TEXT,                -- JSON list
    notes         TEXT,
    created_at    TEXT
);

CREATE TABLE IF NOT EXISTS splits (
    id            TEXT PRIMARY KEY,
    dataset_id    TEXT NOT NULL,
    strategy      TEXT NOT NULL,
    fracs         TEXT,                -- JSON
    counts        TEXT,                -- JSON
    per_class     TEXT,                -- JSON: fold -> class -> n
    group_col     TEXT,
    index_hash    TEXT,
    indices       TEXT,                -- JSON: fold -> [row indices]
    gate          TEXT,                -- JSON
    created_at    TEXT
);

CREATE TABLE IF NOT EXISTS runs (
    id            TEXT PRIMARY KEY,
    dataset_id    TEXT NOT NULL,
    split_id      TEXT NOT NULL,
    config        TEXT,                -- JSON
    status        TEXT DEFAULT 'queued',   -- queued | running | done | failed
    stage         TEXT,
    progress      REAL DEFAULT 0,
    history       TEXT,                -- JSON list，每 epoch 一条
    metrics       TEXT,                -- JSON：test 段 + baseline
    confusion     TEXT,                -- JSON 混淆矩阵
    per_class     TEXT,                -- JSON
    model_path    TEXT,
    error         TEXT,
    started_at    TEXT,
    finished_at   TEXT,
    created_at    TEXT
);

CREATE TABLE IF NOT EXISTS models (
    id            TEXT PRIMARY KEY,
    run_id        TEXT NOT NULL,
    dataset_id    TEXT,
    name          TEXT NOT NULL,
    version       INTEGER DEFAULT 1,
    task          TEXT,
    stage         TEXT DEFAULT 'candidate',   -- candidate | production | archived | rejected
    metrics       TEXT,
    bundle_path   TEXT,
    created_at    TEXT
);

CREATE TABLE IF NOT EXISTS audit (
    id            TEXT PRIMARY KEY,
    ts            TEXT,
    actor         TEXT,
    action        TEXT,
    object_type   TEXT,
    object_id     TEXT,
    detail        TEXT
);

CREATE INDEX IF NOT EXISTS idx_runs_dataset ON runs(dataset_id);
CREATE INDEX IF NOT EXISTS idx_splits_dataset ON splits(dataset_id);
CREATE INDEX IF NOT EXISTS idx_models_run ON models(run_id);
CREATE INDEX IF NOT EXISTS idx_audit_obj ON audit(object_type, object_id);
"""

JSON_COLS = {
    "class_counts", "profile", "gate_codes", "fracs", "counts", "per_class",
    "indices", "gate", "config", "history", "metrics", "confusion", "detail",
}


def now() -> str:
    return datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M:%S")


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:10]}"


def connect() -> sqlite3.Connection:
    conn = sqlite3.connect(config.DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=DELETE")   # WAL 在部分盘符只读，统一用 DELETE
    conn.execute("PRAGMA busy_timeout=20000")
    return conn


def init() -> None:
    with connect() as c:
        c.executescript(SCHEMA)


def _load(row: sqlite3.Row) -> dict:
    d = dict(row)
    for k, v in d.items():
        if k in JSON_COLS and isinstance(v, str) and v:
            try:
                d[k] = json.loads(v)
            except json.JSONDecodeError:
                d[k] = None
    return d


def _dump(data: dict) -> dict:
    out = {}
    for k, v in data.items():
        if k in JSON_COLS and v is not None and not isinstance(v, str):
            out[k] = json.dumps(v, ensure_ascii=False)
        else:
            out[k] = v
    return out


def _insert(table: str, data: dict) -> dict:
    raw = dict(data)                 # 调用方拿到的仍是 Python 对象，不是 JSON 字符串
    dumped = _dump(data)
    cols = ", ".join(dumped)
    ph = ", ".join("?" * len(dumped))
    with connect() as c:
        c.execute(f"INSERT INTO {table} ({cols}) VALUES ({ph})", list(dumped.values()))
    return raw


def _update(table: str, rid: str, data: dict) -> None:
    data = _dump(data)
    if not data:
        return
    sets = ", ".join(f"{k}=?" for k in data)
    with connect() as c:
        c.execute(f"UPDATE {table} SET {sets} WHERE id=?", [*data.values(), rid])


def _get(table: str, rid: str) -> dict | None:
    with connect() as c:
        row = c.execute(f"SELECT * FROM {table} WHERE id=?", (rid,)).fetchone()
    return _load(row) if row else None


def _list(table: str, where: str = "", args: tuple = (), order: str = "created_at DESC",
          limit: int = 500) -> list[dict]:
    sql = f"SELECT * FROM {table}"
    if where:
        sql += f" WHERE {where}"
    sql += f" ORDER BY {order} LIMIT ?"
    with connect() as c:
        rows = c.execute(sql, (*args, limit)).fetchall()
    return [_load(r) for r in rows]


# ---------------- datasets ----------------
def insert_dataset(data: dict) -> dict:
    data.setdefault("id", new_id("ds"))
    data.setdefault("created_at", now())
    data.setdefault("gate_status", "pending")
    return _insert("datasets", data)


def update_dataset(did: str, **kw: Any) -> None:
    _update("datasets", did, kw)


def get_dataset(did: str) -> dict | None:
    return _get("datasets", did)


def list_datasets() -> list[dict]:
    return _list("datasets")


# ---------------- splits ----------------
def insert_split(data: dict) -> dict:
    data.setdefault("id", new_id("sp"))
    data.setdefault("created_at", now())
    return _insert("splits", data)


def get_split(sid: str) -> dict | None:
    return _get("splits", sid)


def latest_split(dataset_id: str) -> dict | None:
    rows = _list("splits", "dataset_id=?", (dataset_id,), limit=1)
    return rows[0] if rows else None


# ---------------- runs ----------------
def insert_run(data: dict) -> dict:
    data.setdefault("id", new_id("run"))
    data.setdefault("created_at", now())
    data.setdefault("status", "queued")
    return _insert("runs", data)


def update_run(rid: str, **kw: Any) -> None:
    _update("runs", rid, kw)


def get_run(rid: str) -> dict | None:
    return _get("runs", rid)


def list_runs(dataset_id: str | None = None) -> list[dict]:
    if dataset_id:
        return _list("runs", "dataset_id=?", (dataset_id,))
    return _list("runs")


# ---------------- models ----------------
def insert_model(data: dict) -> dict:
    data.setdefault("id", new_id("mdl"))
    data.setdefault("created_at", now())
    data.setdefault("stage", "candidate")
    data.setdefault("version", 1)
    return _insert("models", data)


def update_model(mid: str, **kw: Any) -> None:
    _update("models", mid, kw)


def get_model(mid: str) -> dict | None:
    return _get("models", mid)


def list_models(include_archived: bool = False) -> list[dict]:
    if include_archived:
        return _list("models")
    return _list("models", "COALESCE(stage,'candidate') NOT IN ('archived','rejected')")


# ---------------- audit ----------------
def audit(actor: str, action: str, object_type: str, object_id: str, detail: dict | None = None) -> None:
    _insert("audit", {
        "id": new_id("aud"), "ts": now(), "actor": actor, "action": action,
        "object_type": object_type, "object_id": object_id, "detail": detail or {},
    })


def list_audit(object_type: str | None = None, object_id: str | None = None,
               limit: int = 200) -> list[dict]:
    where, args = [], ()
    if object_type:
        where.append("object_type=?")
        args += (object_type,)
    if object_id:
        where.append("object_id=?")
        args += (object_id,)
    return _list("audit", " AND ".join(where), args, order="ts DESC", limit=limit)


init()
