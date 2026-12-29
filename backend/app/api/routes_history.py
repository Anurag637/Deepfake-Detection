from __future__ import annotations

import json
import mimetypes

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import FileResponse, Response
from sqlalchemy import asc, desc, func, or_, select
from sqlalchemy.orm import Session

from app.core.security import get_user_enforcing_mode
from app.db.database import get_db
from app.db.models import AnalysisRecord, User
from app.schemas.analysis import (
    AnalysisNoteUpdate,
    AnalysisResponse,
    HistoryItemSummary,
    HistoryListResponse,
    HistoryStats,
)
from app.services.pdf_report import build_forensic_pdf
from app.services.storage import artifact_path, artifact_url, delete_analysis_artifacts

router = APIRouter(tags=["history"])


def _row_to_summary(row: AnalysisRecord) -> HistoryItemSummary:
    return HistoryItemSummary(
        id=row.id,
        created_at=row.created_at,
        filename=row.filename,
        media_type=row.media_type,  # type: ignore[arg-type]
        file_size_bytes=row.file_size_bytes,
        sha256_hash=row.sha256_hash,
        verdict=row.verdict,  # type: ignore[arg-type]
        risk_level=row.risk_level,  # type: ignore[arg-type]
        fake_probability=row.fake_probability,
        authenticity_score=row.authenticity_score,
        confidence=row.confidence,
        agreement_score=row.agreement_score,
        processing_ms=row.processing_ms,
        is_starred=row.is_starred,
        thumbnail_url=artifact_url(row.id, row.thumbnail_artifact),
        summary=row.summary,
    )


def _row_to_response(row: AnalysisRecord) -> AnalysisResponse:
    data = json.loads(row.result_json)
    data["is_starred"] = row.is_starred
    data["notes"] = row.notes or ""
    return AnalysisResponse.model_validate(data)


@router.get("/history", response_model=HistoryListResponse)
def list_history(
    q: str = Query(default="", max_length=120),
    media_type: str = Query(default="all"),
    verdict: str = Query(default="all"),
    starred_only: bool = Query(default=False),
    sort_by: str = Query(default="created_at"),
    sort_dir: str = Query(default="desc"),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    user: User | None = Depends(get_user_enforcing_mode),
    db: Session = Depends(get_db),
):
    stmt = select(AnalysisRecord)
    count_stmt = select(func.count(AnalysisRecord.id))
    if user:
        stmt = stmt.where(AnalysisRecord.user_id == user.id)
        count_stmt = count_stmt.where(AnalysisRecord.user_id == user.id)

    if q.strip():
        pattern = f"%{q.strip()}%"
        cond = or_(
            AnalysisRecord.filename.ilike(pattern),
            AnalysisRecord.sha256_hash.ilike(pattern),
            AnalysisRecord.summary.ilike(pattern),
        )
        stmt = stmt.where(cond)
        count_stmt = count_stmt.where(cond)
    if media_type != "all":
        stmt = stmt.where(AnalysisRecord.media_type == media_type)
        count_stmt = count_stmt.where(AnalysisRecord.media_type == media_type)
    if verdict != "all":
        stmt = stmt.where(AnalysisRecord.verdict == verdict)
        count_stmt = count_stmt.where(AnalysisRecord.verdict == verdict)
    if starred_only:
        stmt = stmt.where(AnalysisRecord.is_starred.is_(True))
        count_stmt = count_stmt.where(AnalysisRecord.is_starred.is_(True))

    sort_col = {
        "created_at": AnalysisRecord.created_at,
        "filename": AnalysisRecord.filename,
        "fake_probability": AnalysisRecord.fake_probability,
        "authenticity_score": AnalysisRecord.authenticity_score,
        "processing_ms": AnalysisRecord.processing_ms,
    }.get(sort_by, AnalysisRecord.created_at)
    order_fn = asc if sort_dir.lower() == "asc" else desc

    total = int(db.scalar(count_stmt) or 0)
    rows = db.scalars(
        stmt.order_by(order_fn(sort_col)).offset((page - 1) * page_size).limit(page_size)
    ).all()

    return HistoryListResponse(
        items=[_row_to_summary(r) for r in rows],
        total=total,
        page=page,
        page_size=page_size,
    )


@router.get("/history/stats", response_model=HistoryStats)
def history_stats(user: User | None = Depends(get_user_enforcing_mode), db: Session = Depends(get_db)):
    user_filter = [AnalysisRecord.user_id == user.id] if user else []
    total = int(db.scalar(select(func.count(AnalysisRecord.id)).where(*user_filter)) or 0)
    verdict_rows = db.execute(
        select(AnalysisRecord.verdict, func.count(AnalysisRecord.id))
        .where(*user_filter)
        .group_by(AnalysisRecord.verdict)
    ).all()
    media_rows = db.execute(
        select(AnalysisRecord.media_type, func.count(AnalysisRecord.id))
        .where(*user_filter)
        .group_by(AnalysisRecord.media_type)
    ).all()
    avg_fp = float(db.scalar(select(func.avg(AnalysisRecord.fake_probability)).where(*user_filter)) or 0.0)
    avg_ms = float(db.scalar(select(func.avg(AnalysisRecord.processing_ms)).where(*user_filter)) or 0.0)
    flagged = int(
        db.scalar(
            select(func.count(AnalysisRecord.id)).where(
                *user_filter,
                AnalysisRecord.verdict.in_(["Suspicious", "Likely Manipulated"]),
            )
        )
        or 0
    )
    starred = int(
        db.scalar(
            select(func.count(AnalysisRecord.id)).where(
                *user_filter, AnalysisRecord.is_starred.is_(True)
            )
        )
        or 0
    )
    return HistoryStats(
        total_scans=total,
        by_verdict={k: int(v) for k, v in verdict_rows},
        by_media_type={k: int(v) for k, v in media_rows},
        avg_fake_probability=round(avg_fp, 4),
        avg_processing_ms=round(avg_ms, 1),
        flagged_count=flagged,
        starred_count=starred,
    )


@router.get("/history/{analysis_id}", response_model=AnalysisResponse)
def get_history_item(
    analysis_id: str,
    user: User | None = Depends(get_user_enforcing_mode),
    db: Session = Depends(get_db),
):
    row = db.get(AnalysisRecord, analysis_id)
    if not row or (user and row.user_id is not None and row.user_id != user.id):
        raise HTTPException(status_code=404, detail="Analysis record not found.")
    return _row_to_response(row)


@router.patch("/history/{analysis_id}", response_model=AnalysisResponse)
def update_history_item(
    analysis_id: str,
    payload: AnalysisNoteUpdate,
    user: User | None = Depends(get_user_enforcing_mode),
    db: Session = Depends(get_db),
):
    row = db.get(AnalysisRecord, analysis_id)
    if not row or (user and row.user_id is not None and row.user_id != user.id):
        raise HTTPException(status_code=404, detail="Analysis record not found.")
    if payload.is_starred is not None:
        row.is_starred = payload.is_starred
    if payload.notes is not None:
        row.notes = payload.notes
    db.commit()
    db.refresh(row)
    return _row_to_response(row)


@router.delete("/history/{analysis_id}")
def delete_history_item(
    analysis_id: str,
    user: User | None = Depends(get_user_enforcing_mode),
    db: Session = Depends(get_db),
):
    row = db.get(AnalysisRecord, analysis_id)
    if not row or (user and row.user_id is not None and row.user_id != user.id):
        raise HTTPException(status_code=404, detail="Analysis record not found.")
    db.delete(row)
    db.commit()
    delete_analysis_artifacts(analysis_id)
    return {"deleted": True, "id": analysis_id}


@router.get("/history/{analysis_id}/report.pdf")
def export_pdf_report(
    analysis_id: str,
    user: User | None = Depends(get_user_enforcing_mode),
    db: Session = Depends(get_db),
):
    row = db.get(AnalysisRecord, analysis_id)
    if not row or (user and row.user_id is not None and row.user_id != user.id):
        raise HTTPException(status_code=404, detail="Analysis record not found.")
    analysis = _row_to_response(row)
    pdf_bytes = build_forensic_pdf(analysis)
    safe_stem = "".join(c if c.isalnum() or c in "-_" else "_" for c in analysis.filename)[:40]
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="verilens_{safe_stem}_{analysis.id[:8]}.pdf"'},
    )


@router.get("/history/{analysis_id}/report.json")
def export_json_report(
    analysis_id: str,
    user: User | None = Depends(get_user_enforcing_mode),
    db: Session = Depends(get_db),
):
    row = db.get(AnalysisRecord, analysis_id)
    if not row or (user and row.user_id is not None and row.user_id != user.id):
        raise HTTPException(status_code=404, detail="Analysis record not found.")
    analysis = _row_to_response(row)
    return Response(
        content=analysis.model_dump_json(indent=2),
        media_type="application/json",
        headers={"Content-Disposition": f'attachment; filename="verilens_{analysis.id[:8]}.json"'},
    )


@router.get("/media/{analysis_id}/{filename}")
def get_media_artifact(analysis_id: str, filename: str):
    try:
        path = artifact_path(analysis_id, filename)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not path.exists() or not path.is_file():
        raise HTTPException(status_code=404, detail="Artifact not found.")
    mime, _ = mimetypes.guess_type(path.name)
    return FileResponse(path, media_type=mime or "application/octet-stream")
