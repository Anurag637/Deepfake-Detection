from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

MediaType = Literal["image", "video", "audio", "webcam"]
VerdictType = Literal["Authentic", "Inconclusive", "Suspicious", "Likely Manipulated"]
RiskLevel = Literal["low", "moderate", "high", "critical"]


class ModelScore(BaseModel):
    model_key: str
    hf_id: str
    display_name: str
    short_name: str
    architecture: str
    modality: Literal["image", "audio"]
    weight: float
    fake_probability: float
    real_probability: float
    predicted_label: str
    latency_ms: int
    device: str
    raw_labels: dict[str, float] = Field(default_factory=dict)
    error: str | None = None


class FaceRegion(BaseModel):
    index: int
    bbox: tuple[int, int, int, int]  # x, y, w, h
    detector: str
    crop_artifact: str | None = None
    fake_probability: float | None = None
    model_scores: list[ModelScore] = Field(default_factory=list)


class SignalIndicator(BaseModel):
    name: str
    category: str
    value: float
    normalized_risk: float  # 0 (benign) .. 1 (anomalous)
    unit: str = ""
    status: Literal["normal", "elevated", "anomalous", "info"]
    interpretation: str


class ImageForensicsResult(BaseModel):
    ela_mean: float
    ela_std: float
    ela_max: float
    ela_hotspot_ratio: float
    fft_high_freq_ratio: float
    fft_radial_slope: float
    fft_periodic_peak_score: float
    noise_variance: float
    noise_kurtosis: float
    noise_uniformity_score: float
    sharpness_laplacian: float
    color_channel_corr: float
    heuristic_risk: float
    indicators: list[SignalIndicator] = Field(default_factory=list)
    artifacts: dict[str, str] = Field(default_factory=dict)


class MetadataReport(BaseModel):
    format: str | None = None
    mode: str | None = None
    width: int | None = None
    height: int | None = None
    aspect_ratio: str | None = None
    file_size_bytes: int
    sha256_hash: str
    has_exif: bool = False
    camera_make: str | None = None
    camera_model: str | None = None
    software: str | None = None
    datetime_original: str | None = None
    has_c2pa_hint: bool = False
    ai_software_markers: list[str] = Field(default_factory=list)
    exif_tags: dict[str, str] = Field(default_factory=dict)
    container_info: dict[str, Any] = Field(default_factory=dict)


class FrameScore(BaseModel):
    frame_index: int
    timestamp_sec: float
    fake_probability: float
    face_detected: bool
    face_count: int
    face_fake_probability: float | None = None
    model_probs: dict[str, float] = Field(default_factory=dict)
    sharpness: float = 0.0
    motion_diff: float | None = None
    keyframe_artifact: str | None = None
    ela_mean: float | None = None


class TemporalAnalysis(BaseModel):
    frames_sampled: int
    total_frames_estimate: int
    source_fps: float
    duration_sec: float
    faces_detected_frames: int
    mean_fake_prob: float
    max_fake_prob: float
    p90_fake_prob: float
    std_fake_prob: float
    fake_frame_ratio: float
    temporal_flicker_score: float
    peak_timestamp_sec: float
    frames: list[FrameScore] = Field(default_factory=list)


class AudioSegmentScore(BaseModel):
    segment_index: int
    start_sec: float
    end_sec: float
    fake_probability: float
    rms_db: float
    is_silent: bool = False


class AudioForensicsResult(BaseModel):
    sample_rate: int
    channels: int
    duration_sec: float
    codec: str | None = None
    rms_mean: float
    rms_std: float
    silence_ratio: float
    spectral_centroid_hz: float
    spectral_rolloff_hz: float
    spectral_flatness: float
    high_freq_energy_ratio: float
    zero_crossing_rate: float
    clipping_ratio: float
    bandwidth_cutoff_hz: float
    heuristic_risk: float
    segments: list[AudioSegmentScore] = Field(default_factory=list)
    indicators: list[SignalIndicator] = Field(default_factory=list)
    artifacts: dict[str, str] = Field(default_factory=dict)


class FindingItem(BaseModel):
    severity: Literal["info", "low", "medium", "high"]
    title: str
    detail: str
    source: str


class AnalysisResponse(BaseModel):
    id: str
    created_at: datetime
    filename: str
    media_type: MediaType
    mime_type: str
    file_size_bytes: int
    sha256_hash: str
    width: int | None = None
    height: int | None = None
    duration_sec: float | None = None

    verdict: VerdictType
    risk_level: RiskLevel
    fake_probability: float
    authenticity_score: float
    confidence: float
    agreement_score: float
    processing_ms: int
    summary: str
    is_starred: bool = False
    notes: str = ""

    neural_score: float | None = None
    face_score: float | None = None
    audio_score: float | None = None
    forensic_heuristic_score: float | None = None
    fusion_breakdown: dict[str, float] = Field(default_factory=dict)

    model_scores: list[ModelScore] = Field(default_factory=list)
    audio_model_scores: list[ModelScore] = Field(default_factory=list)
    faces: list[FaceRegion] = Field(default_factory=list)
    image_forensics: ImageForensicsResult | None = None
    audio_forensics: AudioForensicsResult | None = None
    temporal: TemporalAnalysis | None = None
    metadata: MetadataReport | None = None
    findings: list[FindingItem] = Field(default_factory=list)
    artifacts: dict[str, str] = Field(default_factory=dict)
    thumbnail_url: str | None = None
    saliency_method: str | None = None


class BatchAnalysisResponse(BaseModel):
    batch_id: str
    total: int
    succeeded: int
    failed: int
    results: list[AnalysisResponse] = Field(default_factory=list)
    errors: list[dict[str, str]] = Field(default_factory=list)


class JobStatus(BaseModel):
    job_id: str
    status: Literal["queued", "running", "completed", "failed"]
    progress: float  # 0..100
    stage: str
    filename: str
    media_type: MediaType
    created_at: datetime
    analysis_id: str | None = None
    result: AnalysisResponse | None = None
    error: str | None = None


class HistoryItemSummary(BaseModel):
    id: str
    created_at: datetime
    filename: str
    media_type: MediaType
    file_size_bytes: int
    sha256_hash: str
    verdict: VerdictType
    risk_level: RiskLevel
    fake_probability: float
    authenticity_score: float
    confidence: float
    agreement_score: float
    processing_ms: int
    is_starred: bool
    thumbnail_url: str | None = None
    summary: str


class HistoryListResponse(BaseModel):
    items: list[HistoryItemSummary]
    total: int
    page: int
    page_size: int


class HistoryStats(BaseModel):
    total_scans: int
    by_verdict: dict[str, int]
    by_media_type: dict[str, int]
    avg_fake_probability: float
    avg_processing_ms: float
    flagged_count: int
    starred_count: int


class AnalysisNoteUpdate(BaseModel):
    is_starred: bool | None = None
    notes: str | None = Field(default=None, max_length=4000)


class ModelInfoResponse(BaseModel):
    key: str
    hf_id: str
    display_name: str
    short_name: str
    modality: Literal["image", "audio"]
    architecture: str
    output_mode: str
    size_mb: float
    license: str
    enabled: bool
    weight: float
    loaded: bool
    cached_locally: bool
    device: str | None = None
    load_time_ms: int | None = None
    last_error: str | None = None
    specialty: str
    description: str
    caveat: str | None = None
    source_url: str


class SettingsPayload(BaseModel):
    enabled_models: dict[str, bool] = Field(default_factory=dict)
    model_weights: dict[str, float] = Field(default_factory=dict)
    fake_threshold: float = Field(default=0.55, ge=0.1, le=0.95)
    suspicious_threshold: float = Field(default=0.35, ge=0.05, le=0.85)
    video_sample_fps: float = Field(default=1.0, ge=0.2, le=5.0)
    video_max_frames: int = Field(default=24, ge=4, le=80)
    enable_saliency: bool = True
    analyze_faces: bool = True
    analyze_video_audio: bool = True


class HealthResponse(BaseModel):
    status: str
    version: str
    device: str
    gpu_name: str | None = None
    gpu_memory_gb: float | None = None
    cuda_available: bool
    loaded_models: list[str]
    total_scans: int
    ffmpeg_via_pyav: bool
