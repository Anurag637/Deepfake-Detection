from __future__ import annotations

import re
import uuid
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.rate_limit import client_ip_from_request, rate_limiter
from app.core.security import (
    PLAN_QUOTAS,
    TOKEN_COOKIE_NAME,
    TOKEN_TTL_SECONDS,
    create_access_token,
    get_current_user,
    hash_password,
    verify_password,
)
from app.db.database import get_db
from app.db.models import ApiKey, UsageEvent, User
from app.schemas.saas import (
    AuthResponse,
    PlanSwitchRequest,
    UserLoginRequest,
    UserProfileResponse,
    UserRegisterRequest,
    UserUpdateRequest,
)

router = APIRouter(prefix="/auth", tags=["auth"])

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
DEMO_EMAIL = "demo@verilens.ai"
DEMO_PASSWORD = "VeriLensDemo2026!"


def _month_start_utc() -> datetime:
    now = datetime.now(timezone.utc)
    return now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)


def count_user_scans_this_month(db: Session, user_id: str) -> int:
    start = _month_start_utc()
    return int(
        db.scalar(
            select(func.count(UsageEvent.id)).where(
                UsageEvent.user_id == user_id,
                UsageEvent.created_at >= start,
            )
        )
        or 0
    )


def build_user_profile(db: Session, user: User) -> UserProfileResponse:
    scans_month = count_user_scans_this_month(db, user.id)
    active_keys = int(
        db.scalar(
            select(func.count(ApiKey.id)).where(
                ApiKey.user_id == user.id,
                ApiKey.revoked_at.is_(None),
            )
        )
        or 0
    )
    return UserProfileResponse(
        id=user.id,
        email=user.email,
        full_name=user.full_name,
        role=user.role,
        plan=user.plan,  # type: ignore[arg-type]
        monthly_scan_quota=user.monthly_scan_quota,
        scans_this_month=scans_month,
        active_api_keys=active_keys,
        created_at=user.created_at,
        last_login_at=user.last_login_at,
    )


def _issue_session(response: Response, user: User, db: Session) -> AuthResponse:
    token = create_access_token(user.id, user.email, user.role)
    response.set_cookie(
        key=TOKEN_COOKIE_NAME,
        value=token,
        httponly=True,
        secure=settings.cookie_secure,
        samesite="lax",
        max_age=TOKEN_TTL_SECONDS,
        path="/",
    )
    return AuthResponse(access_token=token, user=build_user_profile(db, user))


@router.post("/register", response_model=AuthResponse, status_code=status.HTTP_201_CREATED)
def register(
    request: Request,
    payload: UserRegisterRequest,
    response: Response,
    db: Session = Depends(get_db),
):
    rate_limiter.check("auth_register", client_ip_from_request(request), settings.rate_limit_auth_per_min)
    email = payload.email.strip().lower()
    if not _EMAIL_RE.match(email):
        raise HTTPException(status_code=400, detail="Please enter a valid email address.")
    exists = db.scalar(select(User).where(User.email == email))
    if exists:
        raise HTTPException(status_code=409, detail="An account with this email already exists.")

    now = datetime.now(timezone.utc)
    user = User(
        id=uuid.uuid4().hex,
        email=email,
        full_name=payload.full_name.strip(),
        password_hash=hash_password(payload.password),
        role="user",
        plan="free",
        monthly_scan_quota=PLAN_QUOTAS["free"],
        is_active=True,
        created_at=now,
        last_login_at=now,
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    return _issue_session(response, user, db)


@router.post("/login", response_model=AuthResponse)
def login(
    request: Request,
    payload: UserLoginRequest,
    response: Response,
    db: Session = Depends(get_db),
):
    rate_limiter.check("auth_login", client_ip_from_request(request), settings.rate_limit_auth_per_min)
    email = payload.email.strip().lower()
    user = db.scalar(select(User).where(User.email == email))
    if not user or not verify_password(payload.password, user.password_hash):
        raise HTTPException(status_code=401, detail="Invalid email or password.")
    if not user.is_active:
        raise HTTPException(status_code=403, detail="This account has been deactivated.")

    user.last_login_at = datetime.now(timezone.utc)
    db.commit()
    db.refresh(user)
    return _issue_session(response, user, db)


@router.post("/demo", response_model=AuthResponse)
def demo_login(response: Response, db: Session = Depends(get_db)):
    """Provide a frictionless local sandbox demo workspace for evaluating the SaaS platform."""
    user = db.scalar(select(User).where(User.email == DEMO_EMAIL))
    now = datetime.now(timezone.utc)
    if not user:
        user = User(
            id=uuid.uuid4().hex,
            email=DEMO_EMAIL,
            full_name="Anurag Pandey (Demo)",
            password_hash=hash_password(DEMO_PASSWORD),
            role="user",
            plan="pro",
            monthly_scan_quota=PLAN_QUOTAS["pro"],
            is_active=True,
            created_at=now,
            last_login_at=now,
        )
        db.add(user)
    else:
        user.last_login_at = now
    db.commit()
    db.refresh(user)
    return _issue_session(response, user, db)


@router.post("/logout")
def logout(response: Response):
    response.delete_cookie(key=TOKEN_COOKIE_NAME, path="/")
    return {"ok": True}


@router.get("/me", response_model=UserProfileResponse)
def me(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    return build_user_profile(db, user)


@router.patch("/me", response_model=UserProfileResponse)
def update_profile(
    payload: UserUpdateRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    if payload.full_name is not None:
        user.full_name = payload.full_name.strip()
    if payload.new_password is not None:
        if not payload.current_password or not verify_password(
            payload.current_password, user.password_hash
        ):
            raise HTTPException(status_code=400, detail="Current password is incorrect.")
        user.password_hash = hash_password(payload.new_password)
    db.commit()
    db.refresh(user)
    return build_user_profile(db, user)


@router.post("/plan", response_model=UserProfileResponse)
def switch_sandbox_plan(
    payload: PlanSwitchRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Switch self-hosted sandbox tier to test quota UX across Free/Pro/Enterprise plans."""
    user.plan = payload.plan
    user.monthly_scan_quota = PLAN_QUOTAS[payload.plan]
    db.commit()
    db.refresh(user)
    return build_user_profile(db, user)
