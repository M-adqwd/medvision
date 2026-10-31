"""登录与会话：单账号 + 签名 Cookie。

设计取舍：
1. **密码不落明文**。环境变量给明文密码，启动时用 pbkdf2-sha256 + 随机盐算哈希，
   只把哈希留在进程内存里比对；服务器上 .env 权限 600。
2. **会话无状态**。Cookie 里存 `user|过期时间|HMAC签名`，服务重启不掉线，
   也不需要额外的 session 表；签名密钥首次运行生成后持久化到 data/.session_secret。
3. **默认拒绝**。除白名单（登录页、登录接口、健康检查）外，一律要求会话；
   API 返回 401 JSON 信封，页面请求 302 跳登录页。
4. **防爆破**。同一 IP 连续失败 5 次锁 5 分钟，计数在内存里，重启清零。
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import os
import secrets
import time
from collections import defaultdict, deque
from pathlib import Path

from fastapi import Request
from fastapi.responses import JSONResponse, RedirectResponse
from starlette.middleware.base import BaseHTTPMiddleware

import config

COOKIE = "mv_session"
TTL = 12 * 3600          # 12 小时
MAX_FAILS = 5
LOCK_SECONDS = 300

# 不需要登录就能访问的路径
PUBLIC = {"/login", "/api/login", "/api/health", "/favicon.ico"}


def _secret() -> bytes:
    """会话签名密钥：环境变量优先，否则持久化到磁盘（权限 600）。"""
    env = os.environ.get("MV_SECRET")
    if env:
        return env.encode()
    p = config.DATA_DIR / ".session_secret"
    if p.exists():
        return p.read_bytes()
    s = secrets.token_bytes(32)
    p.write_bytes(s)
    try:
        os.chmod(p, 0o600)
    except OSError:
        pass
    return s


SECRET = _secret()
USER = os.environ.get("MV_AUTH_USER", "admin")
_RAW = os.environ.get("MV_AUTH_PASSWORD", "")
_SALT = os.environ.get("MV_AUTH_SALT", "").encode() or SECRET[:16]


def _hash(pwd: str, salt: bytes) -> bytes:
    return hashlib.pbkdf2_hmac("sha256", pwd.encode(), salt, 120_000)


PWD_HASH = _hash(_RAW, _SALT) if _RAW else b""
_fails: dict[str, deque] = defaultdict(deque)


def auth_enabled() -> bool:
    """没配密码就不启用登录（本地开发、测试不受影响）。"""
    return bool(_RAW)


def verify(user: str, pwd: str) -> bool:
    if not auth_enabled():
        return False
    return hmac.compare_digest(user, USER) and hmac.compare_digest(_hash(pwd, _SALT), PWD_HASH)


def issue(user: str) -> str:
    payload = f"{user}|{int(time.time()) + TTL}".encode()
    sig = hmac.new(SECRET, payload, hashlib.sha256).digest()
    b = lambda x: base64.urlsafe_b64encode(x).decode().rstrip("=")  # noqa: E731
    return f"{b(payload)}.{b(sig)}"


def valid(token: str | None) -> bool:
    if not token or "." not in token:
        return False
    try:
        pad = lambda s: s + "=" * (-len(s) % 4)  # noqa: E731
        payload = base64.urlsafe_b64decode(pad(token.split(".")[0]))
        sig = base64.urlsafe_b64decode(pad(token.split(".")[1]))
    except Exception:  # noqa: BLE001
        return False
    if not hmac.compare_digest(sig, hmac.new(SECRET, payload, hashlib.sha256).digest()):
        return False
    try:
        user, exp = payload.decode().rsplit("|", 1)
    except ValueError:
        return False
    return user == USER and int(exp) > time.time()


def client_ip(request: Request) -> str:
    fwd = request.headers.get("x-forwarded-for")
    return (fwd.split(",")[0].strip() if fwd else (request.client.host if request.client else "?"))


def locked(ip: str) -> bool:
    q = _fails[ip]
    now = time.time()
    while q and now - q[0] > LOCK_SECONDS:
        q.popleft()
    return len(q) >= MAX_FAILS


def note_fail(ip: str) -> None:
    _fails[ip].append(time.time())


def clear_fail(ip: str) -> None:
    _fails.pop(ip, None)


class AuthMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        if not auth_enabled():
            return await call_next(request)
        path = request.url.path
        if path in PUBLIC or path.startswith("/static/"):
            return await call_next(request)
        if valid(request.cookies.get(COOKIE)):
            return await call_next(request)
        if path.startswith("/api/"):
            return JSONResponse(
                status_code=401,
                content={"error": {"code": "E4010", "message": "未登录或会话已过期",
                                   "hint": "请先登录", "details": {}}},
            )
        return RedirectResponse("/login", status_code=302)
