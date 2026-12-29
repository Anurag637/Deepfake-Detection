from __future__ import annotations

import logging
import threading
import uuid
from datetime import datetime, timezone
import io
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, Query, Request, UploadFile
from PIL import Image, UnidentifiedImageError
from sqlalchemy.orm import Session

from app.api.routes_auth import count_user_scans_this_month
from app.core.config import (
    ALLOWED_AUDIO_EXTENSIONS,
    ALLOWED_IMAGE_EXTENSIONS,
    ALLOWED_VIDEO_EXTENSIONS,
    settings,
)
from app.core.rate_limit import client_ip_from_request, rate_limiter
from app.core.security import get_user_enforcing_mode
from app.db.database import SessionLocal, get_db
from app.db.models import User
from app.schemas.analysis import AnalysisResponse, BatchAnalysisResponse, JobStatus
from app.services.pipeline import run_audio_analysis, run_image_analysis, run_video_analysis
from app.services.settings_service import get_settings_payload

logger = logging.getLogger(__name__)
router = APIRouter(tags=["analyze"])

_JOBS: dict[str, JobStatus] = {}
_JOBS_LOCK = threading.Lock()


def check_user_quota(db: Session, user: User | None, needed: int = 1) -> None:
    if not user:
        return
    used = count_user_scans_this_month(db, user.id)
    if used + needed > user.monthly_scan_quota:
        raise HTTPException(
            status_code=429,
            detail=(
                f"Monthly scan quota reached ({used}/{user.monthly_scan_quota}). "
                "Upgrade your plan in Billing & Usage to continue scanning."
            ),
        )


def _validate_upload(filename: str, data: bytes, allowed: set[str], max_mb: int) -> None:
    ext = Path(filename or "").suffix.lower()
    if ext not in allowed:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file format '{ext or 'unknown'}'. Allowed: {', '.join(sorted(allowed))}",
        )
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(data) > max_mb * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds maximum allowed size of {max_mb} MB.",
        )


def _validate_image_content(data: bytes) -> None:
    """Reject spoofed non-image bytes and decompression bombs before inference."""
    Image.MAX_IMAGE_PIXELS = settings.max_image_pixels
    try:
        with Image.open(io.BytesIO(data)) as im:
            im.verify()
    except Image.DecompressionBombError as exc:
        raise HTTPException(
            status_code=413,
            detail="Image dimensions exceed safe pixel limits.",
        ) from exc
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is not a valid or supported image.",
        ) from exc


def _update_job(job_id: str, **kwargs) -> None:
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if job:
            _JOBS[job_id] = job.model_copy(update=kwargs)


def _trim_jobs() -> None:
    with _JOBS_LOCK:
        if len(_JOBS) > 60:
            ordered = sorted(_JOBS.items(), key=lambda kv: kv[1].created_at)
            for k, _ in ordered[: len(_JOBS) - 40]:
                _JOBS.pop(k, None)


def _source_from_request(request: Request, fallback: str = "web") -> str:
    return "api" if getattr(request.state, "auth_via", None) == "api_key" else fallback


@router.post("/analyze/image", response_model=AnalysisResponse)
async def analyze_image(
    request: Request,
    file: UploadFile = File(...),
    user: User | None = Depends(get_user_enforcing_mode),
    db: Session = Depends(get_db),
):
    rate_limiter.check("analyze", client_ip_from_request(request), settings.rate_limit_analyze_per_min)
    data = await file.read()
    _validate_upload(file.filename or "image.jpg", data, ALLOWED_IMAGE_EXTENSIONS, settings.max_image_mb)
    _validate_image_content(data)
    check_user_quota(db, user, 1)
    user_settings = get_settings_payload(db)
    try:
        return run_image_analysis(
            db,
            raw_bytes=data,
            filename=file.filename or "image.jpg",
            mime_type=file.content_type or "image/jpeg",
            user_settings=user_settings,
            media_type="image",
            persist=True,
            user_id=user.id if user else None,
            source=_source_from_request(request, "web"),
        )
    except Exception as exc:
        logger.exception("Image analysis failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"Image analysis failed: {exc}") from exc


@router.post("/analyze/frame", response_model=AnalysisResponse)
async def analyze_webcam_frame(
    request: Request,
    file: UploadFile = File(...),
    persist: bool = Query(default=False),
    user: User | None = Depends(get_user_enforcing_mode),
    db: Session = Depends(get_db),
):
    rate_limiter.check("frame", client_ip_from_request(request), max(40, settings.rate_limit_analyze_per_min * 2))
    data = await file.read()
    _validate_upload(file.filename or "frame.jpg", data, ALLOWED_IMAGE_EXTENSIONS, 10)
    _validate_image_content(data)
    if persist:
        check_user_quota(db, user, 1)
    user_settings = get_settings_payload(db)
    try:
        return run_image_analysis(
            db,
            raw_bytes=data,
            filename=file.filename or "webcam-frame.jpg",
            mime_type=file.content_type or "image/jpeg",
            user_settings=user_settings,
            media_type="webcam",
            persist=persist,
            user_id=user.id if user else None,
            source="webcam",
        )
    except Exception as exc:
        logger.exception("Webcam frame analysis failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"Frame analysis failed: {exc}") from exc


@router.post("/analyze/batch", response_model=BatchAnalysisResponse)
async def analyze_batch(
    request: Request,
    files: list[UploadFile] = File(...),
    user: User | None = Depends(get_user_enforcing_mode),
    db: Session = Depends(get_db),
):
    rate_limiter.check("analyze", client_ip_from_request(request), settings.rate_limit_analyze_per_min)
    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded.")
    if len(files) > settings.max_batch_files:
        raise HTTPException(
            status_code=400, detail=f"Maximum {settings.max_batch_files} files per batch."
        )
    check_user_quota(db, user, len(files))
    user_settings = get_settings_payload(db)
    results: list[AnalysisResponse] = []
    errors: list[dict[str, str]] = []
    uid = user.id if user else None

    for f in files:
        name = f.filename or "item"
        try:
            data = await f.read()
            ext = Path(name).suffix.lower()
            if ext in ALLOWED_IMAGE_EXTENSIONS:
                _validate_upload(name, data, ALLOWED_IMAGE_EXTENSIONS, settings.max_image_mb)
                res = run_image_analysis(
                    db, data, name, f.content_type or "image/jpeg", user_settings,
                    user_id=uid, source="batch",
                )
                results.append(res)
            elif ext in ALLOWED_AUDIO_EXTENSIONS:
                _validate_upload(name, data, ALLOWED_AUDIO_EXTENSIONS, settings.max_audio_mb)
                res = run_audio_analysis(
                    db, data, name, f.content_type or "audio/wav", user_settings,
                    user_id=uid, source="batch",
                )
                results.append(res)
            else:
                raise HTTPException(status_code=400, detail=f"Unsupported batch file format: {ext}")
        except HTTPException as exc:
            errors.append({"filename": name, "error": str(exc.detail)})
        except Exception as exc:
            errors.append({"filename": name, "error": str(exc)})

    return BatchAnalysisResponse(
        batch_id=uuid.uuid4().hex[:16],
        total=len(files),
        succeeded=len(results),
        failed=len(errors),
        results=results,
        errors=errors,
    )


def _run_video_job(
    job_id: str, raw_bytes: bytes, filename: str, mime_type: str, user_id: str | None, source: str
) -> None:
    db = SessionLocal()
    try:
        _update_job(job_id, status="running", progress=4.0, stage="Preparing video pipeline...")
        user_settings = get_settings_payload(db)
        res = run_video_analysis(
            db,
            raw_bytes=raw_bytes,
            filename=filename,
            mime_type=mime_type,
            user_settings=user_settings,
            progress_cb=lambda p, s: _update_job(job_id, progress=round(p, 1), stage=s),
            user_id=user_id,
            source=source,
        )
        _update_job(
            job_id,
            status="completed",
            progress=100.0,
            stage="Analysis complete",
            analysis_id=res.id,
            result=res,
        )
    except Exception as exc:
        logger.exception("Video job %s failed: %s", job_id, exc)
        _update_job(job_id, status="failed", progress=100.0, stage="Failed", error=str(exc))
    finally:
        db.close()


def _run_audio_job(
    job_id: str, raw_bytes: bytes, filename: str, mime_type: str, user_id: str | None, source: str
) -> None:
    db = SessionLocal()
    try:
        _update_job(job_id, status="running", progress=5.0, stage="Preparing audio pipeline...")
        user_settings = get_settings_payload(db)
        res = run_audio_analysis(
            db,
            raw_bytes=raw_bytes,
            filename=filename,
            mime_type=mime_type,
            user_settings=user_settings,
            progress_cb=lambda p, s: _update_job(job_id, progress=round(p, 1), stage=s),
            user_id=user_id,
            source=source,
        )
        _update_job(
            job_id,
            status="completed",
            progress=100.0,
            stage="Analysis complete",
            analysis_id=res.id,
            result=res,
        )
    except Exception as exc:
        logger.exception("Audio job %s failed: %s", job_id, exc)
        _update_job(job_id, status="failed", progress=100.0, stage="Failed", error=str(exc))
    finally:
        db.close()


@router.post("/analyze/video", response_model=JobStatus)
async def analyze_video(
    request: Request,
    file: UploadFile = File(...),
    user: User | None = Depends(get_user_enforcing_mode),
    db: Session = Depends(get_db),
):
    rate_limiter.check("analyze", client_ip_from_request(request), settings.rate_limit_analyze_per_min)
    data = await file.read()
    name = file.filename or "video.mp4"
    _validate_upload(name, data, ALLOWED_VIDEO_EXTENSIONS, settings.max_video_mb)
    check_user_quota(db, user, 1)
    _trim_jobs()
    job_id = uuid.uuid4().hex[:24]
    job = JobStatus(
        job_id=job_id,
        status="queued",
        progress=0.0,
        stage="Queued for video forensics",
        filename=Path(name).name,
        media_type="video",
        created_at=datetime.now(timezone.utc),
    )
    with _JOBS_LOCK:
        _JOBS[job_id] = job
    thread = threading.Thread(
        target=_run_video_job,
        args=(job_id, data, name, file.content_type or "video/mp4", user.id if user else None, _source_from_request(request, "web")),
        daemon=True,
    )
    thread.start()
    return job


@router.post("/analyze/audio", response_model=JobStatus)
async def analyze_audio(
    request: Request,
    file: UploadFile = File(...),
    user: User | None = Depends(get_user_enforcing_mode),
    db: Session = Depends(get_db),
):
    rate_limiter.check("analyze", client_ip_from_request(request), settings.rate_limit_analyze_per_min)
    data = await file.read()
    name = file.filename or "audio.wav"
    _validate_upload(name, data, ALLOWED_AUDIO_EXTENSIONS, settings.max_audio_mb)
    check_user_quota(db, user, 1)
    _trim_jobs()
    job_id = uuid.uuid4().hex[:24]
    job = JobStatus(
        job_id=job_id,
        status="queued",
        progress=0.0,
        stage="Queued for audio forensics",
        filename=Path(name).name,
        media_type="audio",
        created_at=datetime.now(timezone.utc),
    )
    with _JOBS_LOCK:
        _JOBS[job_id] = job
    thread = threading.Thread(
        target=_run_audio_job,
        args=(job_id, data, name, file.content_type or "audio/wav", user.id if user else None, _source_from_request(request, "web")),
        daemon=True,
    )
    thread.start()
    return job


@router.get("/jobs/{job_id}", response_model=JobStatus)
def get_job_status(job_id: str):
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")
    return job
