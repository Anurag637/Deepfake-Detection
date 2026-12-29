from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.core.security import get_user_enforcing_mode
from app.db.database import get_db
from app.db.models import User
from app.schemas.analysis import SettingsPayload
from app.services.settings_service import (
    default_settings_payload,
    get_settings_payload,
    save_settings_payload,
)

router = APIRouter(tags=["settings"])


@router.get("/settings", response_model=SettingsPayload)
def read_settings(
    _user: User | None = Depends(get_user_enforcing_mode),
    db: Session = Depends(get_db),
):
    return get_settings_payload(db)


@router.put("/settings", response_model=SettingsPayload)
def update_settings(
    payload: SettingsPayload,
    _user: User | None = Depends(get_user_enforcing_mode),
    db: Session = Depends(get_db),
):
    return save_settings_payload(db, payload)


@router.post("/settings/reset", response_model=SettingsPayload)
def reset_settings(
    _user: User | None = Depends(get_user_enforcing_mode),
    db: Session = Depends(get_db),
):
    return save_settings_payload(db, default_settings_payload())
