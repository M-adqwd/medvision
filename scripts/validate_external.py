"""外部数据集验证：注册 → 门禁 → 患者级切分 → 训练 → 测试集评估 → 报告。

一次跑完一个数据集，全程走 HTTP 接口，等于用平台自己的门禁去卡自己，
而不是在脚本里绕开门禁。任何一步被门禁拦住，就如实记录并停止。
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import requests

API = "http://127.0.0.1:8200"
ROOT = Path(__file__).resolve().parent.parent
REPORT_DIR = ROOT / "runs" / "reports"
# 本机有代理，访问 loopback 必须显式绕过
S = requests.Session()
S.trust_env = False


def call(method: str, path: str, **kw) -> dict:
    r = S.request(method, API + path, timeout=600, **kw)
    try:
        data = r.json()
    except Exception:  # noqa: BLE001
        data = {"raw": r.text[:400]}
    if r.status_code >= 400:
        err = (data or {}).get("error") or {}
        raise RuntimeError(f"HTTP {r.status_code} {err.get('code','')}: {err.get('message')} "
                           f"{err.get('hint','')} {json.dumps(err.get('details') or {}, ensure_ascii=False)[:600]}")
    return data


def wait_run(rid: str, label: str) -> dict:
    last = ""
    while True:
        r = call("GET", f"/api/runs/{rid}")
        cur = f"{r.get('status')} {r.get('stage')} {round((r.get('progress') or 0)*100)}%"
        if cur != last:
            print(f"  [{label}] {cur}", flush=True)
            last = cur
        if r.get("status") in ("done", "failed"):
            return r
        time.sleep(20)


def validate(name: str, data_dir: str, manifest: str, epochs: int = 3,
             img_size: int = 224, backbone: str = "resnet18") -> dict:
    rep: dict = {"name": name, "data_dir": data_dir, "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    print(f"=== {name} 注册", flush=True)
    # 同名数据集已登记过就复用，避免重复扫描产生副本
    existing = [d for d in call("GET", "/api/datasets") if d.get("name") == name]
    if existing:
        did = existing[0]["id"]
        ds = call("GET", f"/api/datasets/{did}")
        ds.update({"n_samples": existing[0]["n_samples"], "n_classes": existing[0]["n_classes"],
                   "class_counts": existing[0]["class_counts"],
                   "gate_status": existing[0]["gate_status"]})
        print(f"  复用已登记数据集 {did}", flush=True)
    else:
        ds = call("POST", "/api/datasets", json={"name": name, "path": data_dir,
                                                 "manifest": manifest})
        did = ds["id"]
    rep["dataset"] = {k: ds.get(k) for k in
                      ("id", "n_samples", "n_classes", "class_counts", "gate_status", "gate_codes")}
    prof = ds.get("profile") or {}
    rep["dataset"]["n_patients"] = prof.get("n_patients")
    rep["dataset"]["images_per_patient"] = round(
        (prof.get("n_samples") or 0) / max(prof.get("n_patients") or 1, 1), 2)
    print(f"  样本 {ds['n_samples']} 类别 {ds['n_classes']} 患者 {prof.get('n_patients')} "
          f"门禁 {ds['gate_status']}", flush=True)
    if ds["gate_status"] == "needs_fix":
        rep["result"] = "blocked_at_profile_gate"
        print("  画像门禁阻断，停止", flush=True)
        return rep

    print("  切分预览", flush=True)
    plan = call("POST", f"/api/datasets/{did}/split", json={"fracs": {"train": 0.7, "val": 0.15, "test": 0.15}})
    rep["split"] = {"strategy": plan["strategy"], "counts": plan["counts"],
                    "gate": plan["gate"], "per_class": plan["per_class"],
                    "notes": plan["notes"]}
    print(f"  策略 {plan['strategy']} 分组列 {plan['group_col']} "
          f"折 {plan['counts']} 门禁 {plan['gate']['status']}", flush=True)
    if plan["gate"]["status"] == "blocked":
        rep["result"] = "blocked_at_split_gate"
        print("  切分门禁阻断，停止。（这正是要的行为：没有患者隔离就不给训）", flush=True)
        return rep

    sp = call("POST", f"/api/datasets/{did}/split:apply", json={"fracs": {"train": 0.7, "val": 0.15, "test": 0.15}})
    rep["split_id"] = sp["split_id"]
    print(f"  切分固化 {sp['split_id']}", flush=True)

    print(f"  开始训练 {backbone} {img_size}px {epochs}e", flush=True)
    run = call("POST", "/api/runs", json={
        "dataset_id": did, "split_id": sp["split_id"],
        "config": {"backbone": backbone, "img_size": img_size, "epochs": epochs,
                   "freeze_epochs": 1, "batch": 32, "lr": 3e-4}})
    rid = run["id"]
    rep["run_id"] = rid
    r = wait_run(rid, name)
    rep["status"] = r.get("status")
    rep["error"] = r.get("error")
    rep["history"] = r.get("history")
    m = (r.get("metrics") or {}).get("test") or {}
    if m:
        rep["metrics"] = {
            "n": m.get("n"), "accuracy": m.get("accuracy"), "macro_f1": m.get("macro_f1"),
            "balanced_accuracy": m.get("balanced_accuracy"), "auc": m.get("auc"),
            "baseline": m.get("baseline"), "gap_vs_baseline": (m.get("gain") or {}).get("accuracy"),
            "per_class": m.get("per_class"), "confusion_matrix": m.get("confusion_matrix"),
        }
        print(f"  测试集 n={m.get('n')} acc={m.get('accuracy')} macroF1={m.get('macro_f1')} "
              f"基线={ (m.get('baseline') or {}).get('accuracy') } AUC={m.get('auc')}", flush=True)
    rep["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    return rep


if __name__ == "__main__":
    name, data_dir, manifest = sys.argv[1], sys.argv[2], sys.argv[3]
    epochs = int(sys.argv[4]) if len(sys.argv) > 4 else 3
    size = int(sys.argv[5]) if len(sys.argv) > 5 else 224
    out = validate(name, data_dir, manifest, epochs=epochs, img_size=size)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    safe = name.replace("/", "-").replace("\\", "-")
    p = REPORT_DIR / f"{safe}.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"报告 → {p}")
