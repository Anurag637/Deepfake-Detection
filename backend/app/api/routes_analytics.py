from __future__ import annotations

from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Depends, Query
from sqlalchemy import desc, func, select
from sqlalchemy.orm import Session

from app.api.routes_auth import count_user_scans_this_month
from app.core.security import get_user_enforcing_mode
from app.db.database import get_db
from app.db.models import AnalysisRecord, ApiKey, UsageEvent, User
from app.schemas.saas import AnalyticsOverviewResponse, DailyVolumePoint, RecentCaseItem
from app.services.storage import artifact_url

router = APIRouter(prefix="/analytics", tags=["analytics"])


@router.get("/overview", response_model=AnalyticsOverviewResponse)
def analytics_overview(
    days: int = Query(default=14, ge=7, le=90),
    user: User | None = Depends(get_user_enforcing_mode),
    db: Session = Depends(get_db),
):
    analysis_filter = [AnalysisRecord.user_id == user.id] if user else []
    event_filter = [UsageEvent.user_id == user.id] if user else []

    total_scans = int(
        db.scalar(select(func.count(AnalysisRecord.id)).where(*analysis_filter)) or 0
    )
    flagged_count = int(
        db.scalar(
            select(func.count(AnalysisRecord.id)).where(
                *analysis_filter,
                AnalysisRecord.verdict.in_(["Suspicious", "Likely Manipulated"]),
            )
        )
        or 0
    )
    avg_auth = float(
        db.scalar(select(func.avg(AnalysisRecord.authenticity_score)).where(*analysis_filter)) or 0.0
    )
    avg_ms = float(
        db.scalar(select(func.avg(AnalysisRecord.processing_ms)).where(*analysis_filter)) or 0.0
    )

    if user:
        scans_month = count_user_scans_this_month(db, user.id)
        quota = user.monthly_scan_quota
        active_keys = int(
            db.scalar(
                select(func.count(ApiKey.id)).where(
                    ApiKey.user_id == user.id,
                    ApiKey.revoked_at.is_(None),
                )
            )
            or 0
        )
    else:
        scans_month = total_scans
        quota = 50
        active_keys = 0

    verdict_rows = db.execute(
        select(AnalysisRecord.verdict, func.count(AnalysisRecord.id))
        .where(*analysis_filter)
        .group_by(AnalysisRecord.verdict)
    ).all()
    media_rows = db.execute(
        select(AnalysisRecord.media_type, func.count(AnalysisRecord.id))
        .where(*analysis_filter)
        .group_by(AnalysisRecord.media_type)
    ).all()
    source_rows = db.execute(
        select(AnalysisRecord.source, func.count(AnalysisRecord.id))
        .where(*analysis_filter)
        .group_by(AnalysisRecord.source)
    ).all()

    # Build continuous daily series for crisp Recharts time-series display
    today = datetime.now(timezone.utc).date()
    start_dt = datetime.combine(today - timedelta(days=days - 1), datetime.min.time(), tzinfo=timezone.utc)
    events = db.execute(
        select(UsageEvent.created_at, UsageEvent.is_flagged).where(
            *event_filter, UsageEvent.created_at >= start_dt
        )
    ).all()

    buckets: dict[str, dict[str, int]] = {}
    for offset in range(days):
        d_key = (today - timedelta(days=days - 1 - offset)).isoformat()
        buckets[d_key] = {"scans": 0, "flagged": 0}

    for created_at, is_flagged in events:
        if created_at is None:
            continue
        d_key = created_at.date().isoformat()
        if d_key in buckets:
            buckets[d_key]["scans"] += 1
            if is_flagged:
                buckets[d_key]["flagged"] += 1

    # Also backfill from AnalysisRecord when UsageEvent table is empty (legacy scans)
    if not events and total_scans > 0:
        a_rows = db.execute(
            select(AnalysisRecord.created_at, AnalysisRecord.verdict).where(
                *analysis_filter, AnalysisRecord.created_at >= start_dt
            )
        ).all()
        for created_at, verdict in a_rows:
            if created_at is None:
                continue
            d_key = created_at.date().isoformat()
            if d_key in buckets:
                buckets[d_key]["scans"] += 1
                if verdict in {"Suspicious", "Likely Manipulated"}:
                    buckets[d_key]["flagged"] += 1

    daily_volume = [
        DailyVolumePoint(date=k[5:], scans=v["scans"], flagged=v["flagged"])
        for k, v in buckets.items()
    ]

    recent_rows = db.scalars(
        select(AnalysisRecord)
        .where(*analysis_filter)
        .order_by(desc(AnalysisRecord.created_at))
        .limit(6)
    ).all()

    recent_cases = [
        RecentCaseItem(
            id=r.id,
            filename=r.filename,
            media_type=r.media_type,
            source=r.source or "web",
            verdict=r.verdict,
            fake_probability=r.fake_probability,
            authenticity_score=r.authenticity_score,
            processing_ms=r.processing_ms,
            created_at=r.created_at,
            thumbnail_url=artifact_url(r.id, r.thumbnail_artifact),
        )
        for r in recent_rows
    ]

    return AnalyticsOverviewResponse(
        total_scans=total_scans,
        scans_this_month=scans_month,
        monthly_scan_quota=quota,
        flagged_count=flagged_count,
        avg_authenticity_score=round(avg_auth, 1),
        avg_processing_ms=round(avg_ms, 1),
        active_api_keys=active_keys,
        daily_volume=daily_volume,
        by_verdict={k: int(v) for k, v in verdict_rows},
        by_media_type={k: int(v) for k, v in media_rows},
        by_source={k: int(v) for k, v in source_rows},
        recent_cases=recent_cases,
    )
