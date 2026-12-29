from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import time
from datetime import datetime, timezone

import bcrypt
from fastapi import Depends, HTTPException, Request, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import settings
from app.db.database import get_db
from app.db.models import ApiKey, User

TOKEN_COOKIE_NAME = "verilens_session"
TOKEN_TTL_SECONDS = 60 * 60 * 24 * 7  # 7 days

PLAN_QUOTAS: dict[str, int] = {
    "free": 50,
    "pro": 1000,
    "enterprise": 25000,
}


def _load_or_create_secret() -> bytes:
    import os

    env_secret = os.environ.get("VERILENS_SECRET_KEY", "").strip()
    if env_secret:
        return env_secret.encode("utf-8")
    settings.ensure_dirs()
    secret_file = settings.data_dir / ".secret_key"
    if secret_file.exists():
        val = secret_file.read_text(encoding="utf-8").strip()
        if len(val) >= 32:
            return val.encode("utf-8")
    generated = secrets.token_urlsafe(48)
    secret_file.write_text(generated, encoding="utf-8")
    return generated.encode("utf-8")


_JWT_SECRET = _load_or_create_secret()


def hash_password(password: str) -> str:
    salt = bcrypt.gensalt(rounds=10)
    return bcrypt.hashpw(password.encode("utf-8"), salt).decode("utf-8")


def verify_password(password: str, password_hash: str) -> bool:
    try:
        return bcrypt.checkpw(password.encode("utf-8"), password_hash.encode("utf-8"))
    except Exception:
        return False


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(token_part: str) -> bytes:
    pad = "=" * ((4 - len(token_part) % 4) % 4)
    return base64.urlsafe_b64decode(token_part + pad)


def create_access_token(user_id: str, email: str, role: str = "user") -> str:
    now = int(time.time())
    header = {"alg": "HS256", "typ": "JWT"}
    payload = {
        "sub": user_id,
        "email": email,
        "role": role,
        "iat": now,
        "exp": now + TOKEN_TTL_SECONDS,
    }
    h = _b64url_encode(json.dumps(header, separators=(",", ":")).encode("utf-8"))
    p = _b64url_encode(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    signing_input = f"{h}.{p}".encode("ascii")
    sig = hmac.new(_JWT_SECRET, signing_input, hashlib.sha256).digest()
    return f"{h}.{p}.{_b64url_encode(sig)}"


def decode_access_token(token: str) -> dict | None:
    try:
        parts = token.split(".")
        if len(parts) != 3:
            return None
        h, p, s = parts
        signing_input = f"{h}.{p}".encode("ascii")
        expected = hmac.new(_JWT_SECRET, signing_input, hashlib.sha256).digest()
        provided = _b64url_decode(s)
        if not hmac.compare_digest(expected, provided):
            return None
        payload = json.loads(_b64url_decode(p).decode("utf-8"))
        if int(payload.get("exp", 0)) < int(time.time()):
            return None
        return payload
    except Exception:
        return None


def hash_api_key(raw_key: str) -> str:
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


def generate_api_key() -> tuple[str, str, str]:
    raw_key = f"vl_live_{secrets.token_urlsafe(24)}"
    prefix = raw_key[:14]
    return raw_key, prefix, hash_api_key(raw_key)


def _extract_credentials(request: Request) -> tuple[str | None, str | None]:
    """Return (jwt_token, api_key) from Authorization header, X-API-Key header, or cookie."""
    auth_header = request.headers.get("Authorization", "").strip()
    x_api_key = request.headers.get("X-API-Key", "").strip()
    jwt_token: str | None = None
    api_key: str | None = None

    if x_api_key.startswith("vl_live_"):
        api_key = x_api_key
    elif auth_header.lower().startswith("bearer "):
        val = auth_header[7:].strip()
        if val.startswith("vl_live_"):
            api_key = val
        elif val:
            jwt_token = val

    if not jwt_token:
        cookie_tok = request.cookies.get(TOKEN_COOKIE_NAME)
        if cookie_tok:
            jwt_token = cookie_tok
    return jwt_token, api_key


def _resolve_user_from_request(request: Request, db: Session) -> User | None:
    jwt_token, api_key = _extract_credentials(request)

    if api_key:
        kh = hash_api_key(api_key)
        key_row = db.scalar(
            select(ApiKey).where(ApiKey.key_hash == kh, ApiKey.revoked_at.is_(None))
        )
        if not key_row:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or revoked API key.",
            )
        user = db.get(User, key_row.user_id)
        if not user or not user.is_active:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="API key owner account is inactive.",
            )
        key_row.last_used_at = datetime.now(timezone.utc)
        key_row.request_count = (key_row.request_count or 0) + 1
        db.commit()
        request.state.auth_via = "api_key"
        return user

    if jwt_token:
        payload = decode_access_token(jwt_token)
        if not payload or "sub" not in payload:
            return None
        user = db.get(User, str(payload["sub"]))
        if user and user.is_active:
            request.state.auth_via = "jwt"
            return user
    return None


def get_optional_user(request: Request, db: Session = Depends(get_db)) -> User | None:
    return _resolve_user_from_request(request, db)


def get_current_user(request: Request, db: Session = Depends(get_db)) -> User:
    user = _resolve_user_from_request(request, db)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required. Sign in or provide a valid API key.",
        )
    return user


def get_user_enforcing_mode(request: Request, db: Session = Depends(get_db)) -> User | None:
    """Require auth when VERILENS_REQUIRE_AUTH=true (public prod), allow local guest mode otherwise."""
    user = _resolve_user_from_request(request, db)
    if settings.require_auth and not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required on this deployment.",
        )
    return user
