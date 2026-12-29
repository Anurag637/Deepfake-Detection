from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

PlanType = Literal["free", "pro", "enterprise"]


class UserRegisterRequest(BaseModel):
    email: str = Field(min_length=5, max_length=255)
    full_name: str = Field(min_length=2, max_length=120)
    password: str = Field(min_length=8, max_length=128)


class UserLoginRequest(BaseModel):
    email: str = Field(min_length=3, max_length=255)
    password: str = Field(min_length=1, max_length=128)


class UserUpdateRequest(BaseModel):
    full_name: str | None = Field(default=None, min_length=2, max_length=120)
    current_password: str | None = None
    new_password: str | None = Field(default=None, min_length=8, max_length=128)


class PlanSwitchRequest(BaseModel):
    plan: PlanType


class UserProfileResponse(BaseModel):
    id: str
    email: str
    full_name: str
    role: str
    plan: PlanType
    monthly_scan_quota: int
    scans_this_month: int
    active_api_keys: int
    created_at: datetime
    last_login_at: datetime | None = None


class AuthResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserProfileResponse


class ApiKeyCreateRequest(BaseModel):
    name: str = Field(min_length=2, max_length=80)


class ApiKeyResponse(BaseModel):
    id: str
    name: str
    key_prefix: str
    created_at: datetime
    last_used_at: datetime | None = None
    request_count: int
    revoked_at: datetime | None = None
    is_active: bool


class ApiKeyCreatedResponse(ApiKeyResponse):
    secret_key: str  # Shown ONCE on creation


class DailyVolumePoint(BaseModel):
    date: str
    scans: int
    flagged: int


class RecentCaseItem(BaseModel):
    id: str
    filename: str
    media_type: str
    source: str
    verdict: str
    fake_probability: float
    authenticity_score: float
    processing_ms: int
    created_at: datetime
    thumbnail_url: str | None = None


class AnalyticsOverviewResponse(BaseModel):
    total_scans: int
    scans_this_month: int
    monthly_scan_quota: int
    flagged_count: int
    avg_authenticity_score: float
    avg_processing_ms: float
    active_api_keys: int
    daily_volume: list[DailyVolumePoint]
    by_verdict: dict[str, int]
    by_media_type: dict[str, int]
    by_source: dict[str, int]
    recent_cases: list[RecentCaseItem]
