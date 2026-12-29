from __future__ import annotations

import json
from datetime import datetime, timezone

from sqlalchemy.orm import Session

from app.core.config import MODEL_SPECS, settings
from app.db.models import AppSetting
from app.schemas.analysis import SettingsPayload

_SETTINGS_KEY = "forensic_config"


def default_settings_payload() -> SettingsPayload:
    return SettingsPayload(
        enabled_models={k: v.default_enabled for k, v in MODEL_SPECS.items()},
        model_weights={k: v.default_weight for k, v in MODEL_SPECS.items()},
        fake_threshold=settings.default_fake_threshold,
        suspicious_threshold=settings.default_suspicious_threshold,
        video_sample_fps=settings.default_video_sample_fps,
        video_max_frames=settings.default_video_max_frames,
        enable_saliency=settings.default_enable_saliency,
        analyze_faces=settings.default_analyze_faces,
        analyze_video_audio=settings.default_analyze_video_audio,
    )


def get_settings_payload(db: Session) -> SettingsPayload:
    defaults = default_settings_payload()
    row = db.get(AppSetting, _SETTINGS_KEY)
    if not row:
        return defaults
    try:
        raw = json.loads(row.value_json)
    except Exception:
        return defaults

    merged_enabled = dict(defaults.enabled_models)
    for k, v in raw.get("enabled_models", {}).items():
        if k in MODEL_SPECS:
            merged_enabled[k] = bool(v)

    merged_weights = dict(defaults.model_weights)
    for k, v in raw.get("model_weights", {}).items():
        if k in MODEL_SPECS:
            try:
                merged_weights[k] = max(0.0, min(5.0, float(v)))
            except (TypeError, ValueError):
                pass

    fake_th = float(raw.get("fake_threshold", defaults.fake_threshold))
    susp_th = float(raw.get("suspicious_threshold", defaults.suspicious_threshold))
    if susp_th >= fake_th:
        susp_th = max(0.05, round(fake_th - 0.15, 2))

    return SettingsPayload(
        enabled_models=merged_enabled,
        model_weights=merged_weights,
        fake_threshold=max(0.1, min(0.95, fake_th)),
        suspicious_threshold=max(0.05, min(0.85, susp_th)),
        video_sample_fps=max(0.2, min(5.0, float(raw.get("video_sample_fps", defaults.video_sample_fps)))),
        video_max_frames=max(4, min(80, int(raw.get("video_max_frames", defaults.video_max_frames)))),
        enable_saliency=bool(raw.get("enable_saliency", defaults.enable_saliency)),
        analyze_faces=bool(raw.get("analyze_faces", defaults.analyze_faces)),
        analyze_video_audio=bool(raw.get("analyze_video_audio", defaults.analyze_video_audio)),
    )


def save_settings_payload(db: Session, payload: SettingsPayload) -> SettingsPayload:
    defaults = default_settings_payload()
    clean_enabled = {k: bool(payload.enabled_models.get(k, defaults.enabled_models[k])) for k in MODEL_SPECS}
    clean_weights = {
        k: max(0.0, min(5.0, float(payload.model_weights.get(k, defaults.model_weights[k]))))
        for k in MODEL_SPECS
    }

    # Ensure at least one image model and one audio model remain selectable if user clears all
    if not any(clean_enabled[k] for k, s in MODEL_SPECS.items() if s.modality == "image"):
        clean_enabled["community_forensics_vit"] = True
    if not any(clean_enabled[k] for k, s in MODEL_SPECS.items() if s.modality == "audio"):
        clean_enabled["wav2vec2_audio_v2"] = True

    susp_th = payload.suspicious_threshold
    fake_th = payload.fake_threshold
    if susp_th >= fake_th:
        susp_th = max(0.05, round(fake_th - 0.15, 2))

    final = SettingsPayload(
        enabled_models=clean_enabled,
        model_weights=clean_weights,
        fake_threshold=fake_th,
        suspicious_threshold=susp_th,
        video_sample_fps=payload.video_sample_fps,
        video_max_frames=payload.video_max_frames,
        enable_saliency=payload.enable_saliency,
        analyze_faces=payload.analyze_faces,
        analyze_video_audio=payload.analyze_video_audio,
    )

    row = db.get(AppSetting, _SETTINGS_KEY)
    serialized = final.model_dump_json()
    now = datetime.now(timezone.utc)
    if row:
        row.value_json = serialized
        row.updated_at = now
    else:
        db.add(AppSetting(key=_SETTINGS_KEY, value_json=serialized, updated_at=now))
    db.commit()
    return final
