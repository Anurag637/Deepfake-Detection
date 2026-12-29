from __future__ import annotations

import io
import logging
import tempfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image, ImageOps

Image.MAX_IMAGE_PIXELS = 25_000_000
from sqlalchemy.orm import Session

from app.db.models import AnalysisRecord, UsageEvent
from app.schemas.analysis import (
    AnalysisResponse,
    FaceRegion,
    FindingItem,
    MetadataReport,
    ModelScore,
    RiskLevel,
    SettingsPayload,
    VerdictType,
)
from app.services.audio_analyzer import analyze_audio_file
from app.services.explainability import generate_saliency_map
from app.services.face_detector import draw_face_annotations, face_detector
from app.services.image_forensics import analyze_image_forensics, extract_image_metadata
from app.services.model_registry import registry
from app.services.storage import artifact_url, compute_sha256_bytes, save_artifact_bytes
from app.services.video_analyzer import analyze_video_file

logger = logging.getLogger(__name__)


def _encode_jpeg(img: Image.Image, max_side: int = 1280, quality: int = 88) -> bytes:
    rgb = img.convert("RGB")
    w, h = rgb.size
    if max(w, h) > max_side:
        scale = max_side / max(w, h)
        rgb = rgb.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=quality, optimize=True)
    return buf.getvalue()


def _weighted_score(scores: list[ModelScore]) -> tuple[float | None, float]:
    valid = [s for s in scores if s.error is None and s.weight > 0]
    if not valid:
        return None, 1.0
    total_w = sum(s.weight for s in valid)
    mean = sum(s.fake_probability * s.weight for s in valid) / total_w
    if len(valid) == 1:
        return round(float(mean), 4), 1.0
    probs = np.array([s.fake_probability for s in valid], dtype=np.float32)
    # Agreement = 1 - normalized std (std max for [0,1] is 0.5)
    agreement = float(np.clip(1.0 - (np.std(probs) / 0.5), 0.0, 1.0))
    return round(float(mean), 4), round(agreement, 4)


def _classify_verdict(
    fake_prob: float,
    agreement: float,
    user_settings: SettingsPayload,
    model_count: int = 2,
) -> tuple[VerdictType, RiskLevel, float]:
    fake_th = user_settings.fake_threshold
    susp_th = user_settings.suspicious_threshold
    if fake_prob >= max(0.78, fake_th + 0.15):
        verdict: VerdictType = "Likely Manipulated"
        risk: RiskLevel = "critical"
    elif fake_prob >= fake_th:
        verdict = "Likely Manipulated"
        risk = "high"
    elif fake_prob >= susp_th:
        if agreement < 0.45:
            verdict = "Inconclusive"
        else:
            verdict = "Suspicious"
        risk = "moderate"
    else:
        if agreement < 0.35 and fake_prob >= 0.25:
            verdict = "Inconclusive"
            risk = "moderate"
        else:
            verdict = "Authentic"
            risk = "low"

    distance = abs(fake_prob - 0.5) * 2.0  # 0..1
    # Never claim 99% certainty when only a single model evaluated the media
    max_conf = 0.84 if model_count <= 1 else 0.96
    raw_conf = 0.58 * distance + 0.42 * agreement
    confidence = float(np.clip(raw_conf, 0.15, max_conf))
    return verdict, risk, round(confidence, 4)


def _build_artifact_urls(analysis_id: str, artifacts: dict[str, str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for k, fname in artifacts.items():
        url = artifact_url(analysis_id, fname)
        if url:
            out[k] = url
    return out


def _persist_record(
    db: Session,
    resp: AnalysisResponse,
    thumb_artifact: str | None,
    user_id: str | None = None,
    source: str = "web",
) -> AnalysisResponse:
    record = AnalysisRecord(
        id=resp.id,
        user_id=user_id,
        source=source,
        created_at=resp.created_at,
        filename=resp.filename[:255],
        media_type=resp.media_type,
        mime_type=resp.mime_type[:100],
        file_size_bytes=resp.file_size_bytes,
        sha256_hash=resp.sha256_hash,
        width=resp.width,
        height=resp.height,
        duration_sec=resp.duration_sec,
        verdict=resp.verdict,
        risk_level=resp.risk_level,
        fake_probability=resp.fake_probability,
        authenticity_score=resp.authenticity_score,
        confidence=resp.confidence,
        agreement_score=resp.agreement_score,
        processing_ms=resp.processing_ms,
        summary=resp.summary,
        thumbnail_artifact=thumb_artifact,
        result_json=resp.model_dump_json(),
        is_starred=False,
        notes="",
    )
    db.add(record)
    db.add(
        UsageEvent(
            id=uuid.uuid4().hex,
            user_id=user_id,
            analysis_id=resp.id,
            source=source,
            media_type=resp.media_type,
            verdict=resp.verdict,
            is_flagged=resp.verdict in {"Suspicious", "Likely Manipulated"},
            latency_ms=resp.processing_ms,
            created_at=resp.created_at,
        )
    )
    db.commit()
    return resp


def _safe_filename(name: str, fallback: str) -> str:
    clean = Path(name or fallback).name.strip()
    return clean[:180] if clean else fallback


def run_image_analysis(
    db: Session,
    raw_bytes: bytes,
    filename: str,
    mime_type: str,
    user_settings: SettingsPayload,
    media_type: str = "image",
    persist: bool = True,
    user_id: str | None = None,
    source: str = "web",
) -> AnalysisResponse:
    t0 = time.perf_counter()
    analysis_id = uuid.uuid4().hex
    created_at = datetime.now(timezone.utc)
    sha256_hash = compute_sha256_bytes(raw_bytes)
    safe_name = _safe_filename(filename, "capture.jpg")

    with Image.open(io.BytesIO(raw_bytes)) as opened:
        rgb_img = ImageOps.exif_transpose(opened).convert("RGB")
    w, h = rgb_img.size

    artifacts: dict[str, str] = {}
    artifacts["original"] = save_artifact_bytes(analysis_id, "original.jpg", _encode_jpeg(rgb_img))

    # 1. Neural multi-architecture ensemble on full image
    model_scores = registry.predict_image(rgb_img, user_settings)
    neural_score, agreement = _weighted_score(model_scores)

    # 2. Face detection + per-face deepfake ensemble
    face_regions: list[FaceRegion] = []
    face_scores_list: list[float] = []
    if user_settings.analyze_faces:
        detected = face_detector.detect(rgb_img, max_faces=6)
        if detected:
            annotated_pairs: list[tuple[tuple[int, int, int, int], float | None]] = []
            for idx, df in enumerate(detected):
                crop_scores = registry.predict_image(df.crop, user_settings)
                fc_prob, _ = _weighted_score(crop_scores)
                if fc_prob is not None:
                    face_scores_list.append(fc_prob)
                crop_file = save_artifact_bytes(
                    analysis_id, f"face_{idx}.jpg", _encode_jpeg(df.crop, max_side=360)
                )
                face_regions.append(
                    FaceRegion(
                        index=idx,
                        bbox=df.bbox,
                        detector=df.detector,
                        crop_artifact=artifact_url(analysis_id, crop_file),
                        fake_probability=fc_prob,
                        model_scores=crop_scores,
                    )
                )
                annotated_pairs.append((df.bbox, fc_prob))
            annotated_img = draw_face_annotations(rgb_img, annotated_pairs)
            artifacts["annotated"] = save_artifact_bytes(
                analysis_id, "annotated.jpg", _encode_jpeg(annotated_img)
            )
    face_score = round(float(max(face_scores_list)), 4) if face_scores_list else None

    # 3. Classical digital forensics (ELA, FFT, noise residual, metadata/C2PA)
    is_webcam = media_type == "webcam"
    img_forensics = analyze_image_forensics(analysis_id, rgb_img, save_maps=(not is_webcam))
    artifacts.update(img_forensics.artifacts)
    metadata = extract_image_metadata(raw_bytes, rgb_img, sha256_hash)

    # 4. Real Gradient×Input Saliency Heatmap
    saliency_method = None
    if user_settings.enable_saliency and not is_webcam:
        sal_file, saliency_method = generate_saliency_map(analysis_id, rgb_img)
        if sal_file:
            artifacts["heatmap"] = sal_file

    # 5. Calibrated multimodal fusion
    fusion: dict[str, float] = {}
    weighted_sum = 0.0
    total_w = 0.0
    if neural_score is not None:
        w_n = 0.62 if face_score is not None else 0.86
        fusion["Vision Ensemble"] = round(w_n, 2)
        weighted_sum += w_n * neural_score
        total_w += w_n
    if face_score is not None:
        w_f = 0.24
        fusion["Face Region Crops"] = w_f
        weighted_sum += w_f * face_score
        total_w += w_f
    w_h = 0.14
    fusion["Classical Forensics"] = w_h
    weighted_sum += w_h * img_forensics.heuristic_risk
    total_w += w_h

    fake_prob = float(weighted_sum / total_w) if total_w > 0 else 0.5
    # Explicit generative software marker slightly elevates suspicion (never hardcodes 100% alone)
    if metadata.ai_software_markers:
        fake_prob = max(fake_prob, min(0.97, fake_prob + 0.18))
    fake_prob = round(float(np.clip(fake_prob, 0.0, 1.0)), 4)

    verdict, risk_level, confidence = _classify_verdict(
        fake_prob,
        agreement,
        user_settings,
        model_count=len([s for s in model_scores if s.error is None]),
    )
    authenticity_score = round((1.0 - fake_prob) * 100.0, 1)

    # Findings synthesis
    findings: list[FindingItem] = []
    if neural_score is not None:
        n_agree = sum(1 for s in model_scores if s.error is None and (s.fake_probability >= 0.5) == (fake_prob >= 0.5))
        n_total = sum(1 for s in model_scores if s.error is None)
        findings.append(
            FindingItem(
                severity="high" if neural_score >= 0.65 else ("medium" if neural_score >= 0.4 else "info"),
                title=f"Vision ensemble scored {neural_score * 100:.1f}% synthetic probability",
                detail=f"{n_agree}/{n_total} active architectures agree with the primary direction (consensus {agreement * 100:.0f}%).",
                source="Neural Ensemble",
            )
        )
    if face_score is not None:
        findings.append(
            FindingItem(
                severity="high" if face_score >= 0.6 else ("medium" if face_score >= 0.35 else "info"),
                title=f"{len(face_regions)} face region(s) inspected (peak {face_score * 100:.1f}% fake)",
                detail="Isolated face crops were re-scored independently to catch localized face swaps.",
                source="Face Forensics",
            )
        )
    if metadata.ai_software_markers:
        findings.append(
            FindingItem(
                severity="high",
                title="AI generator software marker in file metadata",
                detail=f"Detected signature(s): {', '.join(metadata.ai_software_markers)}.",
                source="Metadata",
            )
        )
    if metadata.has_c2pa_hint:
        findings.append(
            FindingItem(
                severity="info",
                title="C2PA / Content Credentials marker detected",
                detail="Header contains JUMBF/C2PA bytes. Inspect with an official C2PA verifier to confirm provenance.",
                source="Provenance",
            )
        )
    elif not metadata.has_exif:
        findings.append(
            FindingItem(
                severity="low",
                title="EXIF camera metadata missing",
                detail="Common for both AI exports and social-media re-compressed photos; treat as weak context only.",
                source="Metadata",
            )
        )
    for ind in img_forensics.indicators:
        if ind.status in {"elevated", "anomalous"}:
            findings.append(
                FindingItem(
                    severity="medium" if ind.status == "anomalous" else "low",
                    title=f"{ind.name}: {ind.value}{ind.unit}",
                    detail=ind.interpretation,
                    source=ind.category,
                )
            )

    summary = (
        f"{verdict} ({authenticity_score:.0f}/100 authenticity). "
        f"Ensemble fake probability {fake_prob * 100:.1f}% across {len([s for s in model_scores if s.error is None])} active vision model(s)"
        + (f", {len(face_regions)} face crop(s)" if face_regions else "")
        + "."
    )
    processing_ms = int((time.perf_counter() - t0) * 1000)

    # Convert forensic artifact keys inside image_forensics to URLs too
    img_forensics_urls = img_forensics.model_copy(
        update={"artifacts": _build_artifact_urls(analysis_id, img_forensics.artifacts)}
    )
    all_urls = _build_artifact_urls(analysis_id, artifacts)

    resp = AnalysisResponse(
        id=analysis_id,
        created_at=created_at,
        filename=safe_name,
        media_type="webcam" if is_webcam else "image",
        mime_type=mime_type or "image/jpeg",
        file_size_bytes=len(raw_bytes),
        sha256_hash=sha256_hash,
        width=w,
        height=h,
        verdict=verdict,
        risk_level=risk_level,
        fake_probability=fake_prob,
        authenticity_score=authenticity_score,
        confidence=confidence,
        agreement_score=agreement,
        processing_ms=processing_ms,
        summary=summary,
        neural_score=neural_score,
        face_score=face_score,
        forensic_heuristic_score=img_forensics.heuristic_risk,
        fusion_breakdown=fusion,
        model_scores=model_scores,
        faces=face_regions,
        image_forensics=img_forensics_urls,
        metadata=metadata,
        findings=findings,
        artifacts=all_urls,
        thumbnail_url=all_urls.get("original"),
        saliency_method=saliency_method,
    )
    if persist:
        return _persist_record(db, resp, artifacts.get("original"), user_id=user_id, source=source)
    return resp


def run_audio_analysis(
    db: Session,
    raw_bytes: bytes,
    filename: str,
    mime_type: str,
    user_settings: SettingsPayload,
    progress_cb: Callable[[float, str], None] | None = None,
    user_id: str | None = None,
    source: str = "web",
) -> AnalysisResponse:
    t0 = time.perf_counter()
    analysis_id = uuid.uuid4().hex
    created_at = datetime.now(timezone.utc)
    sha256_hash = compute_sha256_bytes(raw_bytes)
    safe_name = _safe_filename(filename, "audio.wav")
    suffix = Path(safe_name).suffix.lower() or ".wav"

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(raw_bytes)
        tmp_path = Path(tmp.name)

    try:
        audio_forensics, audio_model_scores = analyze_audio_file(
            analysis_id, tmp_path, user_settings, progress_cb=progress_cb, save_visuals=True
        )
    finally:
        tmp_path.unlink(missing_ok=True)

    audio_score, agreement = _weighted_score(audio_model_scores)
    valid_audio = [s for s in audio_model_scores if s.error is None and s.weight > 0]
    fusion: dict[str, float] = {}
    if audio_score is not None:
        fusion["Audio Neural Ensemble"] = 0.85
        fusion["Acoustic Forensics"] = 0.15
        blended = 0.85 * audio_score + 0.15 * audio_forensics.heuristic_risk
        # Disagreement-safe floor: if one modern detector flags strong synthetic audio (>=70%),
        # do not allow an older detector outputting 0% to silence the warning into "Likely Real"
        max_audio = max(s.fake_probability for s in valid_audio) if valid_audio else audio_score
        if max_audio >= 0.70 and blended < 0.42:
            fake_prob = max(blended, round(0.58 * max_audio, 4))
        else:
            fake_prob = blended
    else:
        fusion["Acoustic Forensics"] = 1.0
        fake_prob = audio_forensics.heuristic_risk
    fake_prob = round(float(np.clip(fake_prob, 0.0, 1.0)), 4)

    verdict, risk_level, confidence = _classify_verdict(
        fake_prob,
        agreement,
        user_settings,
        model_count=len([s for s in audio_model_scores if s.error is None]),
    )
    authenticity_score = round((1.0 - fake_prob) * 100.0, 1)

    findings: list[FindingItem] = []
    if audio_score is not None:
        findings.append(
            FindingItem(
                severity="high" if audio_score >= 0.65 else ("medium" if audio_score >= 0.38 else "info"),
                title=f"Voice spoof detector scored {audio_score * 100:.1f}% synthetic probability",
                detail=f"Analyzed {len(audio_forensics.segments)} overlapping 4-second windows at 16 kHz mono.",
                source="Audio Neural",
            )
        )
    flagged_segs = [s for s in audio_forensics.segments if s.fake_probability >= user_settings.fake_threshold]
    if flagged_segs:
        findings.append(
            FindingItem(
                severity="medium",
                title=f"{len(flagged_segs)}/{len(audio_forensics.segments)} audio segment(s) exceeded threshold",
                detail="Check red-shaded regions in the waveform & segment timeline.",
                source="Timeline",
            )
        )
    for ind in audio_forensics.indicators:
        if ind.status in {"elevated", "anomalous"}:
            findings.append(
                FindingItem(
                    severity="low",
                    title=f"{ind.name}: {ind.value} {ind.unit}".strip(),
                    detail=ind.interpretation,
                    source=ind.category,
                )
            )

    audio_forensics_urls = audio_forensics.model_copy(
        update={"artifacts": _build_artifact_urls(analysis_id, audio_forensics.artifacts)}
    )
    all_urls = _build_artifact_urls(analysis_id, audio_forensics.artifacts)

    metadata = MetadataReport(
        format=(audio_forensics.codec or suffix.lstrip(".")).upper(),
        file_size_bytes=len(raw_bytes),
        sha256_hash=sha256_hash,
        container_info={
            "sample_rate_hz": audio_forensics.sample_rate,
            "channels": audio_forensics.channels,
            "duration_sec": audio_forensics.duration_sec,
            "codec": audio_forensics.codec,
        },
    )

    summary = (
        f"{verdict} ({authenticity_score:.0f}/100 authenticity). "
        f"Voice spoof probability {fake_prob * 100:.1f}% across {len(audio_forensics.segments)} segment(s) "
        f"({audio_forensics.duration_sec:.1f}s clip)."
    )
    processing_ms = int((time.perf_counter() - t0) * 1000)

    resp = AnalysisResponse(
        id=analysis_id,
        created_at=created_at,
        filename=safe_name,
        media_type="audio",
        mime_type=mime_type or "audio/wav",
        file_size_bytes=len(raw_bytes),
        sha256_hash=sha256_hash,
        duration_sec=audio_forensics.duration_sec,
        verdict=verdict,
        risk_level=risk_level,
        fake_probability=fake_prob,
        authenticity_score=authenticity_score,
        confidence=confidence,
        agreement_score=agreement,
        processing_ms=processing_ms,
        summary=summary,
        audio_score=audio_score,
        forensic_heuristic_score=audio_forensics.heuristic_risk,
        fusion_breakdown=fusion,
        audio_model_scores=audio_model_scores,
        audio_forensics=audio_forensics_urls,
        metadata=metadata,
        findings=findings,
        artifacts=all_urls,
        thumbnail_url=all_urls.get("spectrogram"),
    )
    return _persist_record(db, resp, audio_forensics.artifacts.get("spectrogram"), user_id=user_id, source=source)


def run_video_analysis(
    db: Session,
    raw_bytes: bytes,
    filename: str,
    mime_type: str,
    user_settings: SettingsPayload,
    progress_cb: Callable[[float, str], None] | None = None,
    user_id: str | None = None,
    source: str = "web",
) -> AnalysisResponse:
    t0 = time.perf_counter()
    analysis_id = uuid.uuid4().hex
    created_at = datetime.now(timezone.utc)
    sha256_hash = compute_sha256_bytes(raw_bytes)
    safe_name = _safe_filename(filename, "video.mp4")
    suffix = Path(safe_name).suffix.lower() or ".mp4"

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(raw_bytes)
        tmp_path = Path(tmp.name)

    try:
        (
            temporal,
            agg_model_scores,
            face_regions,
            img_forensics,
            audio_forensics,
            audio_model_scores,
            artifacts,
            saliency_method,
            meta,
        ) = analyze_video_file(analysis_id, tmp_path, user_settings, progress_cb=progress_cb)
    finally:
        tmp_path.unlink(missing_ok=True)

    neural_mean, agreement = _weighted_score(agg_model_scores)
    # Use blend of mean + 90th percentile so brief deepfake insertions still raise the verdict!
    video_neural = (
        round(float(0.50 * temporal.mean_fake_prob + 0.50 * temporal.p90_fake_prob), 4)
        if temporal.frames
        else (neural_mean or 0.5)
    )
    face_peak = max((fc.fake_probability for fc in face_regions if fc.fake_probability is not None), default=None)
    visual_risk = (
        round(float(max(video_neural, 0.55 * video_neural + 0.45 * face_peak)), 4)
        if face_peak is not None
        else video_neural
    )
    audio_score, _ = _weighted_score(audio_model_scores) if audio_model_scores else (None, 1.0)

    # Dominant-risk multimodal fusion:
    # A deepfake video with clean/unrecognized audio is STILL fake — never let audio=0% erase video=75%!
    fusion: dict[str, float] = {}
    if audio_score is not None:
        fusion["Video Frame & Face Risk"] = 0.72
        fusion["Audio Voice Risk"] = 0.20
        fusion["Signal Heuristics"] = 0.08
        blended = 0.72 * visual_risk + 0.20 * audio_score + 0.08 * img_forensics.heuristic_risk
        dominant = max(visual_risk * 0.96, audio_score * 0.85, blended)
        fake_prob = round(float(np.clip(dominant, 0.0, 1.0)), 4)
    else:
        fusion["Video Frame & Face Risk"] = 0.88
        fusion["Signal Heuristics"] = 0.12
        blended = 0.88 * visual_risk + 0.12 * img_forensics.heuristic_risk
        fake_prob = round(float(np.clip(max(visual_risk * 0.96, blended), 0.0, 1.0)), 4)

    total_models = len([s for s in agg_model_scores if s.error is None]) + len(
        [s for s in audio_model_scores if s.error is None]
    )
    verdict, risk_level, confidence = _classify_verdict(
        fake_prob, agreement, user_settings, model_count=total_models
    )
    authenticity_score = round((1.0 - fake_prob) * 100.0, 1)

    # Convert relative filenames to URLs
    updated_frames = [
        fr.model_copy(update={"keyframe_artifact": artifact_url(analysis_id, fr.keyframe_artifact)})
        for fr in temporal.frames
    ]
    temporal_urls = temporal.model_copy(update={"frames": updated_frames})
    updated_faces = [
        fc.model_copy(update={"crop_artifact": artifact_url(analysis_id, fc.crop_artifact)})
        for fc in face_regions
    ]
    img_forensics_urls = img_forensics.model_copy(
        update={"artifacts": _build_artifact_urls(analysis_id, img_forensics.artifacts)}
    )
    audio_forensics_urls = (
        audio_forensics.model_copy(
            update={"artifacts": _build_artifact_urls(analysis_id, audio_forensics.artifacts)}
        )
        if audio_forensics
        else None
    )
    all_urls = _build_artifact_urls(analysis_id, artifacts)

    findings: list[FindingItem] = [
        FindingItem(
            severity="high" if video_neural >= 0.6 else ("medium" if video_neural >= 0.35 else "info"),
            title=f"Sampled {temporal.frames_sampled} keyframes — peak {temporal.max_fake_prob * 100:.1f}% fake at {temporal.peak_timestamp_sec:.1f}s",
            detail=(
                f"Mean probability {temporal.mean_fake_prob * 100:.1f}%, P90 {temporal.p90_fake_prob * 100:.1f}%, "
                f"{temporal.fake_frame_ratio * 100:.0f}% of frames exceeded threshold."
            ),
            source="Temporal Video",
        )
    ]
    if temporal.temporal_flicker_score > 0.14:
        findings.append(
            FindingItem(
                severity="medium",
                title=f"Elevated temporal score flicker ({temporal.temporal_flicker_score:.2f})",
                detail="Frame-to-frame prediction volatility can signal unstable face blending or heavy compression.",
                source="Temporal",
            )
        )
    if audio_score is not None:
        findings.append(
            FindingItem(
                severity="high" if audio_score >= 0.6 else ("medium" if audio_score >= 0.35 else "info"),
                title=f"Embedded audio spoof score: {audio_score * 100:.1f}%",
                detail="Audio track was extracted and evaluated independently with Wav2Vec2.",
                source="Multimodal Audio",
            )
        )
    if temporal.faces_detected_frames > 0:
        findings.append(
            FindingItem(
                severity="info",
                title=f"Faces tracked in {temporal.faces_detected_frames}/{temporal.frames_sampled} sampled frames",
                detail="Peak-risk keyframe faces were isolated and re-scored.",
                source="Face Forensics",
            )
        )

    metadata = MetadataReport(
        format=str(meta.get("codec") or suffix.lstrip(".")).upper(),
        width=meta.get("width") if isinstance(meta.get("width"), int) else None,
        height=meta.get("height") if isinstance(meta.get("height"), int) else None,
        file_size_bytes=len(raw_bytes),
        sha256_hash=sha256_hash,
        container_info={
            "source_fps": temporal.source_fps,
            "duration_sec": temporal.duration_sec,
            "total_frames_estimate": temporal.total_frames_estimate,
            "frames_sampled": temporal.frames_sampled,
            "has_audio_track": bool(meta.get("has_audio")),
            "codec": meta.get("codec"),
        },
    )

    summary = (
        f"{verdict} ({authenticity_score:.0f}/100 authenticity). "
        f"Analyzed {temporal.frames_sampled} frames across {temporal.duration_sec:.1f}s"
        + (f" + audio track ({audio_score * 100:.0f}% spoof)" if audio_score is not None else "")
        + "."
    )
    processing_ms = int((time.perf_counter() - t0) * 1000)

    if progress_cb:
        progress_cb(96.0, "Finalizing forensic dossier...")

    resp = AnalysisResponse(
        id=analysis_id,
        created_at=created_at,
        filename=safe_name,
        media_type="video",
        mime_type=mime_type or "video/mp4",
        file_size_bytes=len(raw_bytes),
        sha256_hash=sha256_hash,
        width=metadata.width,
        height=metadata.height,
        duration_sec=temporal.duration_sec,
        verdict=verdict,
        risk_level=risk_level,
        fake_probability=fake_prob,
        authenticity_score=authenticity_score,
        confidence=confidence,
        agreement_score=agreement,
        processing_ms=processing_ms,
        summary=summary,
        neural_score=neural_mean,
        face_score=max((fc.fake_probability for fc in updated_faces if fc.fake_probability is not None), default=None),
        audio_score=audio_score,
        forensic_heuristic_score=img_forensics.heuristic_risk,
        fusion_breakdown=fusion,
        model_scores=agg_model_scores,
        audio_model_scores=audio_model_scores,
        faces=updated_faces,
        image_forensics=img_forensics_urls,
        audio_forensics=audio_forensics_urls,
        temporal=temporal_urls,
        metadata=metadata,
        findings=findings,
        artifacts=all_urls,
        thumbnail_url=all_urls.get("annotated") or all_urls.get("original"),
        saliency_method=saliency_method,
    )
    return _persist_record(
        db,
        resp,
        artifacts.get("annotated") or artifacts.get("original"),
        user_id=user_id,
        source=source,
    )
