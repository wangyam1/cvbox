"""SQLite-default (and optional MySQL) accounts & session-based role authorization."""

from __future__ import annotations

import hashlib
import hmac
import os
import secrets
from contextlib import contextmanager
from typing import Literal

from dotenv import load_dotenv
from fastapi import APIRouter, Cookie, Depends, HTTPException, Response
from pydantic import BaseModel, Field

from .detector import ROOT
from .parcel_store import StoreUnavailable, _sqlite_path, _transaction, storage_backend

router = APIRouter(prefix="/api/access", tags=["账号与角色"])
COOKIE = "hmwk_session"
SESSION_SECONDS = 8 * 60 * 60
Role = Literal["admin", "inspector", "viewer"]
ROLES = {
    "admin": ("管理员", ["read", "inspect", "users"]),
    "inspector": ("核验员", ["read", "inspect"]),
    "viewer": ("查看员", ["read"]),
}


def demo_mode_enabled() -> bool:
    """One-click demo sign-in is enabled only in local demo mode (default on for local SQLite)."""
    raw = os.environ.get("CVBOX_DEMO_MODE", "1").strip().lower()
    return raw in ("1", "true", "yes", "on")


def schema(cursor):
    if storage_backend() == "mysql":
        cursor.execute(
            """CREATE TABLE IF NOT EXISTS qc_users (
            id BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
            username VARCHAR(40) NOT NULL UNIQUE, password_hash VARCHAR(110) NOT NULL,
            role ENUM('admin','inspector','viewer') NOT NULL
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4"""
        )
        cursor.execute(
            """CREATE TABLE IF NOT EXISTS qc_sessions (
            token_hash CHAR(64) PRIMARY KEY, user_id BIGINT UNSIGNED NOT NULL,
            expires_at DATETIME NOT NULL, INDEX (expires_at),
            FOREIGN KEY (user_id) REFERENCES qc_users(id) ON DELETE CASCADE
        ) ENGINE=InnoDB"""
        )


@contextmanager
def access_transaction():
    try:
        with _transaction() as cursor:
            yield cursor
    except StoreUnavailable as error:
        raise HTTPException(503, "无法连接账号数据库。") from error


def password_hash(password, salt=None):
    salt = salt or secrets.token_bytes(16)
    value = hashlib.scrypt(password.encode(), salt=salt, n=16384, r=8, p=1)
    return salt.hex() + ":" + value[:32].hex()


def digest(token):
    return hashlib.sha256(token.encode()).hexdigest()


def public(user):
    label, permissions = ROLES[user["role"]]
    return {**user, "role_label": label, "permissions": permissions}


def _issue_session(cursor, user_id: int, response: Response) -> None:
    token = secrets.token_urlsafe(32)
    cursor.execute("DELETE FROM qc_sessions WHERE expires_at <= UTC_TIMESTAMP()")
    cursor.execute(
        "INSERT INTO qc_sessions VALUES (%s,%s,DATE_ADD(UTC_TIMESTAMP(), INTERVAL %s SECOND))",
        (digest(token), user_id, SESSION_SECONDS),
    )
    response.set_cookie(COOKIE, token, max_age=SESSION_SECONDS, httponly=True, samesite="strict")


def ensure_default_admin() -> tuple[str, str | None]:
    """Idempotently provision an initial admin account on clean first startup."""
    with _transaction() as cursor:
        schema(cursor)
        cursor.execute("SELECT id, username FROM qc_users WHERE role=%s LIMIT 1", ("admin",))
        if cursor.fetchone():
            return "admin", None
        cred_dir = _sqlite_path().parent if storage_backend() == "sqlite" else (ROOT / "instance")
        credential_file = cred_dir / "admin-login.txt"
        credential_file.parent.mkdir(parents=True, exist_ok=True)
        password = secrets.token_urlsafe(14)
        cursor.execute(
            "INSERT OR IGNORE INTO qc_users (username,password_hash,role) VALUES (%s,%s,%s)"
            if storage_backend() == "sqlite"
            else "INSERT IGNORE INTO qc_users (username,password_hash,role) VALUES (%s,%s,%s)",
            ("admin", password_hash(password), "admin"),
        )
        credential_file.write_text(f"admin\n{password}\n", encoding="utf-8")
        return "admin", password


def current_user(hmwk_session: str | None = Cookie(default=None)):
    if not hmwk_session or len(hmwk_session) != 43:
        raise HTTPException(401, "请先登录。")
    with access_transaction() as cursor:
        cursor.execute(
            """SELECT u.id,u.username,u.role FROM qc_users u JOIN qc_sessions s
            ON s.user_id=u.id WHERE s.token_hash=%s AND s.expires_at > UTC_TIMESTAMP()""",
            (digest(hmwk_session),),
        )
        user = cursor.fetchone()
    if not user:
        raise HTTPException(401, "会话已过期，请重新登录。")
    return public(user)


def require_inspect(user=Depends(current_user)):
    if "inspect" not in user["permissions"]:
        raise HTTPException(403, "此角色只有查看权限。")
    return user


def require_admin(user=Depends(current_user)):
    if "users" not in user["permissions"]:
        raise HTTPException(403, "只有管理员可管理账号。")
    return user


class Credentials(BaseModel):
    username: str = Field(pattern=r"^[a-zA-Z0-9_.-]{1,40}$")
    password: str = Field(min_length=6, max_length=128)


class NewUser(Credentials):
    role: Role


class RoleChange(BaseModel):
    role: Role


@router.get("/config")
def access_config(token: str | None = Cookie(default=None, alias=COOKIE)):
    authenticated = False
    if token:
        try:
            with access_transaction() as cursor:
                cursor.execute(
                    """SELECT 1 AS ok FROM qc_sessions s JOIN qc_users u ON u.id=s.user_id
                       WHERE s.token_hash=%s AND s.expires_at > UTC_TIMESTAMP()""",
                    (digest(token),),
                )
                authenticated = cursor.fetchone() is not None
        except Exception:
            authenticated = False
    return {
        "demo_mode": demo_mode_enabled(),
        "storage_backend": storage_backend(),
        "authenticated": authenticated,
    }


@router.post("/demo-login")
def demo_login(response: Response):
    """One-click demo sign-in restricted strictly to local demo mode."""
    if not demo_mode_enabled():
        raise HTTPException(403, "当前环境未开启本机演示模式。")
    ensure_default_admin()
    with access_transaction() as cursor:
        cursor.execute("SELECT id,username,role FROM qc_users WHERE username=%s", ("admin",))
        user = cursor.fetchone()
        if not user:
            cursor.execute("SELECT id,username,role FROM qc_users ORDER BY id LIMIT 1")
            user = cursor.fetchone()
        if not user:
            raise HTTPException(500, "默认管理员初始化失败。")
        _issue_session(cursor, user["id"], response)
    return public(user)


@router.post("/login")
def login(data: Credentials, response: Response):
    ensure_default_admin()
    with access_transaction() as cursor:
        cursor.execute("SELECT id,username,role,password_hash FROM qc_users WHERE username=%s", (data.username,))
        user = cursor.fetchone()
        stored = user.pop("password_hash") if user else password_hash("unused", bytes(16))
        candidate = password_hash(data.password, bytes.fromhex(stored.split(":")[0]))
        if not hmac.compare_digest(candidate, stored) or not user:
            raise HTTPException(401, "用户名或密码错误。")
        _issue_session(cursor, user["id"], response)
    return public(user)


@router.get("/me")
def me(user=Depends(current_user)):
    return user


@router.post("/logout", status_code=204)
def logout(hmwk_session: str | None = Cookie(default=None)):
    if hmwk_session:
        with access_transaction() as cursor:
            cursor.execute("DELETE FROM qc_sessions WHERE token_hash=%s", (digest(hmwk_session),))
    response = Response(status_code=204)
    response.delete_cookie(COOKIE, samesite="strict")
    return response


@router.get("/users", dependencies=[Depends(require_admin)])
def users():
    with access_transaction() as cursor:
        cursor.execute("SELECT id,username,role FROM qc_users ORDER BY id")
        return [public(user) for user in cursor.fetchall()]


@router.post("/users", status_code=201, dependencies=[Depends(require_admin)])
def add_user(user: NewUser):
    with access_transaction() as cursor:
        cursor.execute(
            "INSERT IGNORE INTO qc_users (username,password_hash,role) VALUES (%s,%s,%s)",
            (user.username, password_hash(user.password), user.role),
        )
        if not cursor.rowcount:
            raise HTTPException(409, "该账号已存在。")
        return public(dict(id=cursor.lastrowid, username=user.username, role=user.role))


@router.patch("/users/{user_id}")
def change_role(user_id: int, change: RoleChange, admin=Depends(require_admin)):
    if user_id == admin["id"]:
        raise HTTPException(400, "请由另一位管理员修改此账号角色。")
    with access_transaction() as cursor:
        cursor.execute("SELECT username FROM qc_users WHERE id=%s FOR UPDATE", (user_id,))
        user = cursor.fetchone()
        if not user:
            raise HTTPException(404, "账号不存在。")
        if user["username"] == "admin":
            raise HTTPException(400, "初始管理员角色固定。")
        cursor.execute("UPDATE qc_users SET role=%s WHERE id=%s", (change.role, user_id))
        return public(dict(id=user_id, username=user["username"], role=change.role))


@router.delete("/users/{user_id}", status_code=204)
def delete_user(user_id: int, admin=Depends(require_admin)):
    if user_id == admin["id"]:
        raise HTTPException(400, "不能删除当前登录账号。")
    with access_transaction() as cursor:
        cursor.execute("SELECT username FROM qc_users WHERE id=%s", (user_id,))
        user = cursor.fetchone()
        if not user:
            raise HTTPException(404, "账号不存在。")
        if user["username"] == "admin":
            raise HTTPException(400, "不能删除初始管理员。")
        cursor.execute("DELETE FROM qc_users WHERE id=%s", (user_id,))
    return Response(status_code=204)


def initialize_access():
    """Provision the initial local administrator before starting the web server."""
    load_dotenv(ROOT / ".env")
    user, pwd = ensure_default_admin()
    if pwd:
        print(f"Initial administrator credentials saved to {ROOT / 'instance' / 'admin-login.txt'}")
    else:
        print(f"Administrator account '{user}' ready ({storage_backend()}).")


if __name__ == "__main__":
    initialize_access()
