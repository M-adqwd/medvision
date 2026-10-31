"""medvision 服务入口。

启动：
    cd backend && uvicorn main:app --host 127.0.0.1 --port 8200
前端：http://127.0.0.1:8200/
"""
from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response

import api
import auth
import config
import db

app = FastAPI(title="MedVision · 医学影像模型平台", version="1.0.0")
app.include_router(api.router)
app.add_middleware(auth.AuthMiddleware)


@app.exception_handler(HTTPException)
async def http_exc(_request, exc: HTTPException):
    """统一错误信封：{error:{code,message,hint,details}}。"""
    detail = exc.detail
    if isinstance(detail, dict) and "error" in detail:
        body = detail
    else:
        body = {"error": {"code": f"E{exc.status_code}", "message": str(detail),
                          "hint": "", "details": {}}}
    return JSONResponse(status_code=exc.status_code, content=body)


@app.get("/")
def index():
    p = config.WEB_DIR / "index.html"
    if not p.exists():
        return JSONResponse({"error": {"code": "E0001", "message": "前端未构建"}})
    return FileResponse(p, media_type="text/html; charset=utf-8")


@app.get("/app.js")
def app_js():
    p = config.WEB_DIR / "app.js"
    if p.exists():
        return FileResponse(p, media_type="application/javascript; charset=utf-8")
    raise HTTPException(404, "app.js 不存在")


@app.get("/app.css")
def app_css():
    p = config.WEB_DIR / "app.css"
    if p.exists():
        return FileResponse(p, media_type="text/css; charset=utf-8")
    raise HTTPException(404, "app.css 不存在")


@app.get("/api/db/path")
def db_path() -> dict:
    return {"db": str(config.DB_PATH), "root": str(config.ROOT)}


# ---------------- 登录 ----------------
@app.get("/login")
def login_page():
    p = config.WEB_DIR / "login.html"
    if not p.exists():
        return JSONResponse({"error": {"code": "E0001", "message": "登录页缺失"}})
    return FileResponse(p, media_type="text/html; charset=utf-8")


@app.post("/api/login")
async def do_login(request: Request):
    if not auth.auth_enabled():
        return {"ok": True, "user": "local", "note": "未启用登录"}
    ip = auth.client_ip(request)
    if auth.locked(ip):
        return JSONResponse(status_code=429, content={"error": {
            "code": "E4029", "message": "尝试次数过多，请 5 分钟后再试", "hint": "", "details": {}}})
    try:
        body = await request.json()
    except Exception:  # noqa: BLE001
        body = {}
    user = str(body.get("username", "")).strip()
    pwd = str(body.get("password", ""))
    if not auth.verify(user, pwd):
        auth.note_fail(ip)
        db.audit(user or "?", "login_failed", "auth", ip, {"ip": ip})
        return JSONResponse(status_code=401, content={"error": {
            "code": "E4011", "message": "用户名或密码不正确", "hint": "", "details": {}}})
    auth.clear_fail(ip)
    db.audit(user, "login", "auth", ip, {"ip": ip})
    resp = JSONResponse({"ok": True, "user": user})
    resp.set_cookie(auth.COOKIE, auth.issue(user), max_age=auth.TTL,
                    httponly=True, samesite="lax", path="/")
    return resp


@app.post("/api/logout")
def do_logout(request: Request):
    user = "admin"
    ip = auth.client_ip(request)
    db.audit("admin", "logout", "auth", ip, {"ip": ip})
    resp = JSONResponse({"ok": True})
    resp.delete_cookie(auth.COOKIE, path="/")
    return resp


# 启动时确保表结构存在
db.init()
