from __future__ import annotations

import uuid
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from app.core.security import generate_api_key, get_current_user
from app.db.database import get_db
from app.db.models import ApiKey, User
from app.schemas.saas import ApiKeyCreatedResponse, ApiKeyCreateRequest, ApiKeyResponse

router = APIRouter(prefix="/keys", tags=["api-keys"])


def _to_response(row: ApiKey) -> ApiKeyResponse:
    return ApiKeyResponse(
        id=row.id,
        name=row.name,
        key_prefix=row.key_prefix,
        created_at=row.created_at,
        last_used_at=row.last_used_at,
        request_count=row.request_count or 0,
        revoked_at=row.revoked_at,
        is_active=row.revoked_at is None,
    )


@router.get("", response_model=list[ApiKeyResponse])
def list_api_keys(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    rows = db.scalars(
        select(ApiKey)
        .where(ApiKey.user_id == user.id)
        .order_by(desc(ApiKey.created_at))
    ).all()
    return [_to_response(r) for r in rows]


@router.post("", response_model=ApiKeyCreatedResponse, status_code=status.HTTP_201_CREATED)
def create_api_key(
    payload: ApiKeyCreateRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    raw_key, prefix, key_hash = generate_api_key()
    row = ApiKey(
        id=uuid.uuid4().hex,
        user_id=user.id,
        name=payload.name.strip(),
        key_prefix=prefix,
        key_hash=key_hash,
        created_at=datetime.now(timezone.utc),
        request_count=0,
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    base = _to_response(row)
    return ApiKeyCreatedResponse(**base.model_dump(), secret_key=raw_key)


@router.delete("/{key_id}")
def revoke_api_key(
    key_id: str,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    row = db.get(ApiKey, key_id)
    if not row or row.user_id != user.id:
        raise HTTPException(status_code=404, detail="API key not found.")
    if row.revoked_at is None:
        row.revoked_at = datetime.now(timezone.utc)
        db.commit()
    return {"revoked": True, "id": key_id}
