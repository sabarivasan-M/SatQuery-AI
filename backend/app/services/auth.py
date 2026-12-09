"""Authentication, RBAC, and per-user mission authorization."""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import time

from fastapi import Depends, HTTPException, Request
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import SATQUERY_AUTH_REQUIRED, SATQUERY_SECRET_KEY
from app.db.models import MissionOwnership, User
from app.db.session import get_db

ROLES = {"viewer", "analyst", "admin"}


def hash_password(password: str) -> str:
    salt = os.urandom(16).hex()
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 100_000).hex()
    return f"{salt}${dk}"


def verify_password(password: str, stored: str) -> bool:
    try:
        salt, dk_hex = stored.split("$", 1)
    except ValueError:
        return False
    candidate = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 100_000).hex()
    return hmac.compare_digest(candidate, dk_hex)


def create_access_token(user: User, ttl_seconds: int = 86400) -> str:
    payload = {"sub": user.id, "username": user.username, "role": user.role, "exp": int(time.time()) + ttl_seconds}
    raw = base64.urlsafe_b64encode(json.dumps(payload, separators=(",", ":")).encode("utf-8")).decode("ascii")
    sig = hmac.new(SATQUERY_SECRET_KEY.encode("utf-8"), raw.encode("ascii"), hashlib.sha256).hexdigest()
    return f"{raw}.{sig}"


def decode_access_token(token: str) -> dict:
    try:
        raw, sig = token.split(".", 1)
    except ValueError as exc:
        raise HTTPException(401, "Malformed bearer token.") from exc
    expected = hmac.new(SATQUERY_SECRET_KEY.encode("utf-8"), raw.encode("ascii"), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(sig, expected):
        raise HTTPException(401, "Invalid bearer token signature.")
    payload = json.loads(base64.urlsafe_b64decode(raw.encode("ascii")).decode("utf-8"))
    if int(payload.get("exp", 0)) < int(time.time()):
        raise HTTPException(401, "Bearer token expired.")
    return payload


def get_current_user_optional(request: Request, db: Session = Depends(get_db)) -> User | None:
    auth_header = request.headers.get("Authorization", "")
    if auth_header.startswith("Bearer "):
        token = auth_header.removeprefix("Bearer ").strip()
        payload = decode_access_token(token)
        user = db.get(User, payload["sub"])
        if user is None or not user.is_active:
            raise HTTPException(401, "User account is inactive or missing.")
        return user
    if SATQUERY_AUTH_REQUIRED or os.environ.get("SATQUERY_AUTH_REQUIRED", "false").strip().lower() == "true":
        raise HTTPException(401, "Authentication required.")
    return None


def require_role(*allowed_roles: str):
    def _checker(user: User | None = Depends(get_current_user_optional)) -> User | None:
        if user is None:
            return None
        if user.role not in allowed_roles:
            raise HTTPException(403, f"Role '{user.role}' lacks permission for this action.")
        return user
    return _checker


def assert_mission_access(db: Session, mission_id: str, user: User | None) -> None:
    if user is None or user.role == "admin":
        return
    ownership = db.scalar(select(MissionOwnership).where(MissionOwnership.mission_id == mission_id))
    if ownership is not None and ownership.owner_id != user.id:
        raise HTTPException(403, "You do not have access to this mission.")
