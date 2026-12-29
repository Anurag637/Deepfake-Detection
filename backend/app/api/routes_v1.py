from __future__ import annotations

from fastapi import APIRouter, Depends, File, Query, Request, UploadFile
from sqlalchemy.orm import Session

from app.api.routes_analyze import (
    analyze_audio,
    analyze_image,
    analyze_video,
    get_job_status,
)
from app.api.routes_history import list_history
from app.core.security import get_current_user
from app.db.database import get_db
from app.db.models import User
from app.schemas.analysis import AnalysisResponse, HistoryListResponse, JobStatus

router = APIRouter(prefix="/v1", tags=["public-api-v1"])


@router.post("/analyze/image", response_model=AnalysisResponse)
async def v1_analyze_image(
    request: Request,
    file: UploadFile = File(...),
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    return await analyze_image(request=request, file=file, user=user, db=db)


@router.post("/analyze/video", response_model=JobStatus)
async def v1_analyze_video(
    request: Request,
    file: UploadFile = File(...),
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    return await analyze_video(request=request, file=file, user=user, db=db)


@router.post("/analyze/audio", response_model=JobStatus)
async def v1_analyze_audio(
    request: Request,
    file: UploadFile = File(...),
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    return await analyze_audio(request=request, file=file, user=user, db=db)


@router.get("/jobs/{job_id}", response_model=JobStatus)
def v1_job_status(job_id: str, _user: User = Depends(get_current_user)):
    return get_job_status(job_id)


@router.get("/history", response_model=HistoryListResponse)
def v1_history(
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    return list_history(
        q="",
        media_type="all",
        verdict="all",
        starred_only=False,
        sort_by="created_at",
        sort_dir="desc",
        page=page,
        page_size=page_size,
        user=user,
        db=db,
    )
