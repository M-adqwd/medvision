"""HTTP 接口层。所有失败一律返回结构化错误：{error: {code, message, hint, details}}。

前端要能显示"发生了什么/为什么/怎么修"，所以不能只抛 500 或一句 detail。
"""
from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Body, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, Response

import config
import db
import evaluate as ev
import imaging
import registry
import runner
import splitting
import unified_bridge

router = APIRouter()


def fail(status: int, code: str, message: str, hint: str = "", details=None):
    raise HTTPException(status, {"error": {"code": code, "message": message,
                                          "hint": hint, "details": details or {}}})


# ---------------- 概览 ----------------
@router.get("/api/health")
def health() -> dict:
    return {"ok": True, "service": "medvision", "version": "1.0.0"}


@router.get("/api/overview")
def overview() -> dict:
    ds = db.list_datasets()
    runs = db.list_runs()
    models = db.list_models(include_archived=True)
    return {
        "datasets": len(ds),
        "samples": sum(d.get("n_samples") or 0 for d in ds),
        "runs": len(runs),
        "runs_running": sum(1 for r in runs if r.get("status") == "running"),
        "models": len(models),
        "production": sum(1 for m in models if m.get("stage") == "production"),
        "recent_runs": runs[:5],
        "recent_datasets": ds[:5],
    }


# ---------------- 数据集 ----------------
@router.get("/api/datasets")
def list_datasets() -> list[dict]:
    out = []
    for d in db.list_datasets():
        out.append({k: d.get(k) for k in
                    ("id", "name", "task", "image_root", "n_samples", "n_classes",
                     "class_counts", "gate_status", "gate_codes", "notes", "created_at")})
    return out


@router.post("/api/datasets")
def register_dataset(body: dict = Body(...)) -> dict:
    name = (body.get("name") or "").strip()
    path = (body.get("path") or "").strip()
    manifest = (body.get("manifest") or "").strip() or None
    if not name or not path:
        fail(400, "E1001", "缺少 name 或 path", "例如 {\"name\":\"肺炎\",\"path\":\"D:/data/chest\"}")
    root = Path(path)
    if not root.exists():
        fail(400, "E1101", f"目录不存在：{path}", "确认路径可访问，且为「类别名/图片」结构")
    if not root.is_dir():
        fail(400, "E1101", f"不是目录：{path}", "请传目录路径；zip 请先解包")
    try:
        ds = imaging.register(name, root, task=body.get("task") or "image_classification",
                              notes=body.get("notes") or "",
                              deduplicate=bool(body.get("deduplicate", True)),
                              manifest=manifest)
    except imaging.ScanError as e:
        fail(422, e.code, e.message, e.hint)
    return {k: ds.get(k) for k in
            ("id", "name", "n_samples", "n_classes", "class_counts",
             "gate_status", "gate_codes", "profile")}


@router.get("/api/datasets/{did}")
def get_dataset(did: str) -> dict:
    ds = db.get_dataset(did)
    if not ds:
        fail(404, "E1002", "数据集不存在")
    ds["gate"] = imaging.gate(ds.get("profile") or {})
    ds["splits"] = [{"id": s["id"], "strategy": s["strategy"], "counts": s["counts"],
                     "index_hash": s["index_hash"], "gate": s["gate"],
                     "created_at": s["created_at"]}
                    for s in db._list("splits", "dataset_id=?", (did,), limit=20)]
    return ds


@router.post("/api/datasets/{did}/split")
def preview_split(did: str, body: dict = Body(default={})) -> dict:
    ds = db.get_dataset(did)
    if not ds:
        fail(404, "E1002", "数据集不存在")
    try:
        plan = splitting.plan_from_dataset(
            ds,
            fracs=body.get("fracs"),
            seed=int(body.get("seed", 42)),
            group_col=body.get("group_col") or None)
    except ValueError as e:
        fail(422, "E4001", str(e), "检查索引里的标签列")
    return plan.as_dict()


@router.post("/api/datasets/{did}/split:apply")
def apply_split(did: str, body: dict = Body(default={})) -> dict:
    ds = db.get_dataset(did)
    if not ds:
        fail(404, "E1002", "数据集不存在")
    plan = splitting.plan_from_dataset(
        ds, fracs=body.get("fracs"), seed=int(body.get("seed", 42)),
        group_col=body.get("group_col") or None)
    if not plan.ok:
        fail(422, "E4100", "切分方案未通过门禁，不能固化",
             "查看 gate.issues 修复后重试",
             {"issues": [i.as_dict() for i in plan.issues]})
    sp = splitting.apply_plan(ds, plan)
    return {"split_id": sp["id"], **plan.as_dict()}


@router.get("/api/datasets/{did}/samples")
def dataset_samples(did: str, n: int = Query(12, ge=1, le=48)) -> dict:
    """给前端抽样展示用：随机取 n 张，返回可直接渲染的相对路径。"""
    import random
    ds = db.get_dataset(did)
    if not ds:
        fail(404, "E1002", "数据集不存在")
    index = imaging.load_index(ds)
    rows = index.sample(min(n, len(index)), random_state=7)
    return {"root": ds["image_root"],
            "samples": [{"filepath": r["filepath"], "label": r["label"]} for _, r in rows.iterrows()]}


@router.get("/api/datasets/{did}/image")
def dataset_image(did: str, path: str = Query(...)):
    """按需返回单张图（前端缩略图用），限制在数据集根目录内防目录穿越。

    若图片未随平台一起部署（线上只放了元数据），返回占位图而不是 404，
    否则前端会显示一排破图，看不出是"没上传"还是"坏了"。
    """
    ds = db.get_dataset(did)
    if not ds:
        fail(404, "E1002", "数据集不存在")
    root = Path(ds["image_root"]).resolve()
    target = (root / path).resolve()
    if not str(target).startswith(str(root)):
        fail(403, "E1003", "路径越界")
    if not target.exists():
        svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" width="160" height="120">'
            '<rect width="160" height="120" fill="#F4F4F2" stroke="#E3E1DC"/>'
            '<text x="80" y="56" text-anchor="middle" font-size="11" fill="#8C8A85"'
            ' font-family="sans-serif">图像未随平台部署</text>'
            '<text x="80" y="74" text-anchor="middle" font-size="10" fill="#B4B2A9"'
            ' font-family="sans-serif">仅保留元数据与指标</text></svg>'
        )
        return Response(content=svg, media_type="image/svg+xml",
                        headers={"Cache-Control": "public, max-age=3600"})
    return FileResponse(target)


# ---------------- 统一中间层 ----------------
@router.get("/api/unified")
def list_unified() -> list[dict]:
    return unified_bridge.list_unified()


@router.post("/api/unified")
def build_unified(body: dict = Body(...)) -> dict:
    name = (body.get("name") or "").strip()
    path = (body.get("path") or "").strip()
    if not name or not path:
        fail(400, "E1301", "缺少 name 或 path",
             "例如 {\"name\":\"nih_cxr\",\"kind\":\"manifest\",\"path\":\"D:/data/manifest.csv\",\"modality\":\"xray\"}")
    kind = body.get("kind") or "directory"
    if kind not in ("directory", "manifest", "zip", "npz", "official_split"):
        fail(400, "E1302", f"未知来源类型 {kind}",
             "可选：directory / manifest / zip / npz / official_split")
    try:
        job = unified_bridge.start_build(
            name, kind, path,
            modality=body.get("modality") or "xray",
            route=body.get("route") or "full",
            workers=int(body.get("workers", 4)),
            seed=int(body.get("seed", 42)))
    except ValueError as e:
        fail(422, "E1310", str(e), "换名或删除旧目录后重试")
    return job


@router.get("/api/unified/jobs/{jid}")
def unified_job(jid: str) -> dict:
    job = unified_bridge.job_status(jid)
    if not job:
        fail(404, "E1303", "构建任务不存在或服务已重启")
    return job


@router.get("/api/unified/{name}")
def unified_profile(name: str) -> dict:
    try:
        return unified_bridge.get_profile(name)
    except FileNotFoundError as e:
        fail(404, "E1304", str(e))


@router.post("/api/unified/{name}:import")
def unified_import(name: str, body: dict = Body(default={})) -> dict:
    try:
        return unified_bridge.import_to_platform(name, notes=body.get("notes") or "")
    except FileNotFoundError as e:
        fail(404, "E1304", str(e))
    except ValueError as e:
        fail(422, "E1305", str(e), "检查 profile.json / manifest.csv / split.csv 是否配套")


# ---------------- 训练 ----------------
@router.post("/api/runs")
def create_run(body: dict = Body(...)) -> dict:
    did = body.get("dataset_id")
    sid = body.get("split_id")
    if not did or not sid:
        fail(400, "E5001", "缺少 dataset_id 或 split_id", "先确认切分方案再训练")
    ds = db.get_dataset(did)
    if not ds:
        fail(404, "E1002", "数据集不存在")
    if ds.get("gate_status") == "needs_fix":
        fail(422, "E5002", "数据集未通过画像门禁，不允许训练",
             "先修复 gate 中的阻断项（类别不足/损坏过多/标注冲突）",
             {"gate": imaging.gate(ds.get("profile") or {})})
    cfg = {k: v for k, v in (body.get("config") or {}).items()
           if k in ("backbone", "img_size", "epochs", "batch", "lr",
                    "finetune_lr", "freeze_epochs", "patience")}
    if cfg.get("backbone") and cfg["backbone"] not in config.BACKBONES:
        fail(400, "E5003", f"不支持的 backbone：{cfg['backbone']}",
             f"可选：{list(config.BACKBONES)}")
    try:
        run = runner.start(did, sid, cfg)
    except ValueError as e:
        fail(422, "E5004", str(e), "检查切分方案状态")
    return {k: run.get(k) for k in ("id", "status", "dataset_id", "split_id", "config", "created_at")}


@router.get("/api/runs")
def list_runs(dataset_id: str | None = None) -> list[dict]:
    out = []
    for r in db.list_runs(dataset_id):
        out.append({k: r.get(k) for k in
                    ("id", "dataset_id", "split_id", "status", "stage", "progress",
                     "config", "created_at", "started_at", "finished_at", "error")})
    return out


@router.get("/api/runs/{rid}")
def get_run(rid: str) -> dict:
    r = db.get_run(rid)
    if not r:
        fail(404, "E5005", "训练任务不存在")
    r.pop("confusion", None)
    return r


@router.get("/api/runs/{rid}/log")
def run_log(rid: str, tail: int = Query(200, ge=1, le=4000)) -> dict:
    p = config.RUNS_DIR / "logs" / f"{rid}.log"
    if not p.exists():
        return {"lines": []}
    lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
    return {"lines": lines[-tail:]}


# ---------------- 模型 ----------------
@router.get("/api/models")
def list_models(include_archived: bool = False) -> list[dict]:
    return db.list_models(include_archived=include_archived)


@router.get("/api/models/{mid}")
def get_model(mid: str) -> dict:
    m = db.get_model(mid)
    if not m:
        fail(404, "E6001", "模型不存在")
    m["run"] = db.get_run(m["run_id"])
    m["card"] = registry.model_card(mid)
    return m


@router.post("/api/models/{mid}:release")
def release_model(mid: str, body: dict = Body(default={})) -> dict:
    try:
        res = registry.release(mid, force=bool(body.get("force")))
    except ValueError as e:
        fail(404, "E6001", str(e))
    if not res["pass"]:
        fail(422, "E6100", "发布门未通过", "查看 blocks 逐项修复",
             {"blocks": res["blocks"], "checks": res["checks"]})
    return res


@router.post("/api/models/{mid}:retire")
def retire_model(mid: str, body: dict = Body(default={})) -> dict:
    res = registry.retire(mid, body.get("replacement"))
    if not res["pass"]:
        fail(409, "E6200", res["blocks"][0]["message"], res["blocks"][0]["hint"],
             {"blocks": res["blocks"]})
    return res


@router.post("/api/models/{mid}:smoke")
def smoke_model(mid: str) -> dict:
    return registry.smoke(mid)


@router.get("/api/models/{mid}/card")
def model_card(mid: str) -> dict:
    try:
        return {"model_id": mid, "markdown": registry.model_card(mid)}
    except ValueError as e:
        fail(404, "E6001", str(e))


@router.get("/api/models/{mid}/bundle")
def download_bundle(mid: str):
    m = db.get_model(mid)
    if not m:
        fail(404, "E6001", "模型不存在")
    p = m.get("bundle_path")
    if not p or not Path(p).exists():
        try:
            p = registry.build_bundle(mid)["zip"]
        except Exception as e:  # noqa: BLE001
            fail(422, "E6106", f"打包失败：{e}", "检查权重文件")
    return FileResponse(p, filename=Path(p).name, media_type="application/zip")


@router.post("/api/predict")
async def predict(model_id: str = Form(...), file: UploadFile = File(...)) -> dict:
    raw = await file.read()
    if not raw:
        fail(400, "E1003", "上传文件为空")
    try:
        return registry.predict_bytes(model_id, raw)
    except FileNotFoundError as e:
        fail(404, "E6002", str(e), "该模型权重缺失，无法推理")
    except Exception as e:  # noqa: BLE001
        fail(422, "E6003", f"推理失败：{type(e).__name__}: {e}",
             "确认上传的是图像文件，且模型与任务类型匹配")


# ---------------- 审计 ----------------
@router.get("/api/audit")
def audit_trail(object_type: str | None = None, object_id: str | None = None,
                limit: int = Query(100, ge=1, le=500)) -> list[dict]:
    return db.list_audit(object_type, object_id, limit)
