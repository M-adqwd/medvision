"""训练任务执行器：把 trainer 包成可后台运行、可查询进度、可失败留痕的任务。

训练是最容易"看起来在跑其实已经死了"的环节。所以这里做三件事：
1. 每个 epoch 落库，前端轮询能看到真实进度而不是干等；
2. 日志写入 runs/logs/<id>.log，失败时带最后 40 行；
3. 结束后自动登记模型候选，不需要人工再点一次。
"""
from __future__ import annotations

import threading
import time
import traceback

import config
import db
import evaluate as ev
import trainer


def _log_path(run_id: str):
    d = config.RUNS_DIR / "logs"
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{run_id}.log"


def _append(run_id: str, msg: str) -> None:
    """日志写入。任何失败只降级（内存缓冲+重试），绝不向调用方抛异常——
    教训：Windows 上偶发 OSError 22 曾把整个训练线程带崩。"""
    global _log_fallback
    for attempt in range(3):
        try:
            p = _log_path(run_id)
            with p.open("a", encoding="utf-8") as f:
                f.write(msg + "\n")
                if _log_fallback.get(run_id):
                    for line in _log_fallback.pop(run_id):
                        f.write(line + "\n")
            return
        except OSError:
            time.sleep(0.5 * (attempt + 1))
    _log_fallback.setdefault(run_id, []).append(msg[:400])
    if len(_log_fallback[run_id]) > 200:
        del _log_fallback[run_id][:-100]


_log_fallback: dict[str, list[str]] = {}


def start(dataset_id: str, split_id: str, cfg: dict, actor: str = "system") -> dict:
    ds = db.get_dataset(dataset_id)
    if not ds:
        raise ValueError("数据集不存在")
    sp = db.get_split(split_id)
    if not sp:
        raise ValueError("切分方案不存在")

    gate = sp.get("gate") or {}
    if gate.get("status") == "blocked":
        raise ValueError("切分方案未通过门禁，不能开始训练")

    run = db.insert_run({
        "dataset_id": dataset_id,
        "split_id": split_id,
        "config": cfg,
        "status": "queued",
        "progress": 0.0,
        "stage": "排队中",
    })
    _append(run["id"], f"排队：dataset={dataset_id} split={split_id} cfg={cfg}")
    db.audit(actor, "run.start", "run", run["id"],
             {"dataset_id": dataset_id, "split_id": split_id, "config": cfg})
    threading.Thread(target=_execute, args=(run["id"],), daemon=True).start()
    return run


def _execute(run_id: str) -> None:
    run = db.get_run(run_id)
    if not run:
        return
    ds = db.get_dataset(run["dataset_id"])
    sp = db.get_split(run["split_id"])
    cfg = run.get("config") or {}

    def on_log(msg: str) -> None:
        _append(run_id, msg)
        stage = msg.split("：")[0][:40] if "：" in msg else msg[:40]
        db.update_run(run_id, stage=stage)

    def on_epoch(rec: dict, history: list) -> None:
        total = int(cfg.get("epochs", 8))
        pct = min(0.98, rec["epoch"] / max(total, 1))
        # 冻结阶段不算进主要进度，避免进度条前 20% 走得太快
        db.update_run(run_id, history=history, progress=round(pct, 3),
                      stage=f"epoch {rec['epoch']}/{total}")

    try:
        db.update_run(run_id, status="running", stage="准备数据",
                      started_at=db.now())
        res = trainer.train(
            ds,
            {"indices": sp.get("indices") or {}, "index_hash": sp.get("index_hash")},
            cfg, on_epoch=on_epoch, on_log=on_log)

        metrics = res["metrics"]
        db.update_run(
            run_id,
            status="done",
            progress=1.0,
            stage=f"完成（最优 epoch {res['best_epoch']}）",
            history=res["history"],
            metrics={"test": metrics, "val": res["val_metrics"],
                     "baseline": metrics.get("baseline"),
                     "gain": metrics.get("gain"),
                     "seconds": res["seconds"],
                     "best_epoch": res["best_epoch"],
                     "config": res["config"]},
            confusion={"matrix": metrics["confusion_matrix"], "classes": metrics["classes"]},
            per_class=metrics["per_class"],
            model_path=res["weights_path"],
            finished_at=db.now(),
        )

        # 自动登记候选模型，简化"训练完还得手动建档"
        base = ds.get("name") or ds["id"]
        model = db.insert_model({
            "run_id": run_id,
            "dataset_id": ds["id"],
            "name": f"{base} · {cfg.get('backbone', 'resnet18')}",
            "task": ds.get("task") or "image_classification",
            "metrics": {"test": metrics, "val": res["val_metrics"],
                        "baseline": metrics.get("baseline"),
                        "gain": metrics.get("gain")},
            "stage": "candidate",
        })
        db.update_run(run_id, stage=f"完成，已登记候选模型 {model['id']}")
        _append(run_id, f"候选模型 {model['id']} 已登记")

        # 发布判定：只算结论，不自动放行
        floors = config.RELEASE_FLOOR.get(ds.get("task") or "image_classification", {})
        recall_floor = config.RECALL_FLOOR if (ds.get("n_classes") or 0) == 2 else None
        verdict = ev.verdict(metrics, ds.get("task") or "image_classification",
                             floors, recall_floor)
        _append(run_id, f"发布判定：{'通过' if verdict['pass'] else '未通过'}")
        for c in verdict["checks"]:
            _append(run_id, f"  {c['metric']}={c['value']} 下限 {c['floor']} "
                            f"{'✓' if c['pass'] else '✗'}")
        db.update_run(run_id, metrics={**(run.get("metrics") or {}),
                                       "test": metrics,
                                       "val": res["val_metrics"],
                                       "baseline": metrics.get("baseline"),
                                       "gain": metrics.get("gain"),
                                       "seconds": res["seconds"],
                                       "best_epoch": res["best_epoch"],
                                       "config": res["config"],
                                       "release_verdict": verdict})
    except Exception as e:  # noqa: BLE001
        tb = traceback.format_exc()
        _append(run_id, "训练失败：\n" + tb)
        db.update_run(run_id, status="failed", stage="失败",
                      error=f"{type(e).__name__}: {e}",
                      finished_at=db.now())
