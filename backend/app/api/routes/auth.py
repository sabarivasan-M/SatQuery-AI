"""User registration, login, and profile endpoints."""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import User
from app.db.session import get_db
from app.schemas.schemas import TokenOut, UserOut
from app.services.auth import ROLES, create_access_token, get_current_user_optional, hash_password, verify_password

router = APIRouter(prefix="/api/auth", tags=["authentication"])


class RegisterRequest(BaseModel):
    username: str = Field(min_length=2, max_length=64)
    password: str = Field(min_length=6, max_length=128)
    role: str = "analyst"


class LoginRequest(BaseModel):
    username: str
    password: str


@router.post("/register", response_model=UserOut)
def api_register(req: RegisterRequest, db: Session = Depends(get_db)):
    if req.role not in ROLES:
        raise HTTPException(422, f"Unsupported role '{req.role}'.")
    if db.scalar(select(User).where(User.username == req.username)):
        raise HTTPException(409, "Username already exists.")
    user = User(username=req.username, role=req.role, password_hash=hash_password(req.password))
    db.add(user)
    db.commit()
    db.refresh(user)
    return user


@router.post("/login", response_model=TokenOut)
def api_login(req: LoginRequest, db: Session = Depends(get_db)):
    user = db.scalar(select(User).where(User.username == req.username))
    if user is None or not verify_password(req.password, user.password_hash):
        raise HTTPException(401, "Invalid username or password.")
    if not user.is_active:
        raise HTTPException(403, "User account is disabled.")
    return TokenOut(access_token=create_access_token(user), user=UserOut.model_validate(user))


@router.get("/me", response_model=UserOut | None)
def api_me(user: User | None = Depends(get_current_user_optional)):
    return user
