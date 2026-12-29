from __future__ import annotations

import torch
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.config import MODEL_SPECS, settings
from app.core.security import get_user_enforcing_mode
from app.db.database import get_db
from app.db.models import AnalysisRecord, User
from app.schemas.analysis import HealthResponse, ModelInfoResponse
from app.services.model_registry import registry
from app.services.settings_service import get_settings_payload

router = APIRouter(tags=["models"])


@router.get("/health", response_model=HealthResponse)
def health_check(db: Session = Depends(get_db)):
    total = int(db.scalar(select(func.count(AnalysisRecord.id))) or 0)
    return HealthResponse(
        status="ok",
        version=settings.app_version,
        device=str(registry.device),
        gpu_name=registry.gpu_name,
        gpu_memory_gb=registry.gpu_memory_gb,
        cuda_available=bool(torch.cuda.is_available()),
        loaded_models=registry.list_loaded_keys(),
        total_scans=total,
        ffmpeg_via_pyav=True,
    )


@router.get("/models", response_model=list[ModelInfoResponse])
def list_models(db: Session = Depends(get_db)):
    user_settings = get_settings_payload(db)
    return registry.describe_models(user_settings)


@router.post("/models/{model_key}/load", response_model=ModelInfoResponse)
def load_model(
    model_key: str,
    _user: User | None = Depends(get_user_enforcing_mode),
    db: Session = Depends(get_db),
):
    if model_key not in MODEL_SPECS:
        raise HTTPException(status_code=404, detail=f"Unknown model key: {model_key}")
    try:
        registry.ensure_loaded(model_key)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed loading '{model_key}': {exc}") from exc
    user_settings = get_settings_payload(db)
    return next(m for m in registry.describe_models(user_settings) if m.key == model_key)


@router.post("/models/{model_key}/unload")
def unload_model(model_key: str, _user: User | None = Depends(get_user_enforcing_mode)):
    if model_key not in MODEL_SPECS:
        raise HTTPException(status_code=404, detail=f"Unknown model key: {model_key}")
    unloaded = registry.unload(model_key)
    return {"model_key": model_key, "unloaded": unloaded}
