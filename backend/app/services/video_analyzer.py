from __future__ import annotations

import io
import logging
from pathlib import Path
from typing import Callable

import av
import cv2
import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from app.schemas.analysis import (
    AudioForensicsResult,
    FaceRegion,
    FrameScore,
    ImageForensicsResult,
    ModelScore,
    SettingsPayload,
    TemporalAnalysis,
)
from app.services.audio_analyzer import analyze_audio_file
from app.services.explainability import generate_saliency_map
from app.services.face_detector import draw_face_annotations, face_detector
from app.services.image_forensics import analyze_image_forensics
from app.services.model_registry import registry
from app.services.storage import save_artifact_bytes

logger = logging.getLogger(__name__)


def _weighted_fake(scores: list[ModelScore]) -> float:
    valid = [s for s in scores if s.error is None and s.weight > 0]
    if not valid:
        return 0.5
    return float(sum(s.fake_probability * s.weight for s in valid) / sum(s.weight for s in valid))


def render_temporal_chart_png(
    frames: list[FrameScore], fake_threshold: float = 0.55, susp_threshold: float = 0.35
) -> bytes:
    """Render a sleek dark-obsidian temporal deepfake probability chart PNG."""
    fig, ax = plt.subplots(figsize=(9.2, 3.3), dpi=140)
    fig.patch.set_facecolor("#070b14")
    ax.set_facecolor("#0c1322")

    ts = [f.timestamp_sec for f in frames]
    vals = [f.fake_probability * 100.0 for f in frames]
    face_ts = [f.timestamp_sec for f in frames if f.face_fake_probability is not None]
    face_vals = [f.face_fake_probability * 100.0 for f in frames if f.face_fake_probability is not None]

    # Threshold bands
    ax.axhline(fake_threshold * 100.0, color="#ef4444", linestyle="--", linewidth=1.0, alpha=0.85, label="Likely Fake threshold")
    ax.axhline(susp_threshold * 100.0, color="#f59e0b", linestyle=":", linewidth=1.0, alpha=0.8, label="Suspicious threshold")
    ax.axhspan(fake_threshold * 100.0, 100.0, color="#ef4444", alpha=0.06)

    # Frame risk line & soft fill
    ax.fill_between(ts, vals, 0, color="#38bdf8", alpha=0.14)
    ax.plot(ts, vals, color="#38bdf8", linewidth=2.2, marker="o", markersize=4.5, label="Frame risk (%)")

    if face_ts:
        ax.plot(face_ts, face_vals, color="#a78bfa", linewidth=1.6, linestyle="-", marker="s", markersize=3.5, alpha=0.9, label="Face crop risk (%)")

    # Highlight peak point
    if vals:
        pk_i = int(np.argmax(vals))
        ax.scatter([ts[pk_i]], [vals[pk_i]], color="#ef4444", s=95, zorder=5, edgecolor="#f8fafc", linewidth=1.2)
        ax.annotate(
            f"Peak {vals[pk_i]:.0f}% @ {ts[pk_i]:.1f}s",
            xy=(ts[pk_i], vals[pk_i]),
            xytext=(0, -24 if vals[pk_i] >= 40 else 16),
            textcoords="offset points",
            ha="center",
            fontsize=8,
            fontweight="bold",
            color="#fca5a5",
            bbox=dict(boxstyle="round,pad=0.25", fc="#1e1b2e", ec="#ef4444", lw=0.7),
        )

    ax.set_ylim(0, 104)
    if len(ts) >= 2:
        ax.set_xlim(min(ts), max(ts))
    ax.set_xlabel("Video Timestamp (seconds)", color="#94a3b8", fontsize=9)
    ax.set_ylabel("AI / Fake Risk (%)", color="#94a3b8", fontsize=9)
    ax.set_title("Temporal Manipulation Risk Across Sampled Frames", color="#f1f5f9", fontsize=10.5, fontweight="bold", pad=10)
    ax.tick_params(colors="#64748b", labelsize=8)
    ax.grid(color="#1f2d45", linestyle="-", linewidth=0.5, alpha=0.6)
    for spine in ax.spines.values():
        spine.set_color("#1f2d45")
    ax.legend(loc="upper left", frameon=True, facecolor="#0c1322", edgecolor="#1f2d45", labelcolor="#cbd5e1", fontsize=7.5, ncol=3)
    fig.tight_layout(pad=1.0)
    buf = io.BytesIO()
    fig.savefig(buf, format="PNG", facecolor=fig.get_facecolor())
    plt.close(fig)
    return buf.getvalue()


def _encode_jpeg(img: Image.Image, max_side: int = 960, quality: int = 86) -> bytes:
    rgb = img.convert("RGB")
    w, h = rgb.size
    if max(w, h) > max_side:
        scale = max_side / max(w, h)
        rgb = rgb.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=quality, optimize=True)
    return buf.getvalue()


def extract_video_frames(
    video_path: Path, sample_fps: float = 1.0, max_frames: int = 24
) -> tuple[list[tuple[int, float, Image.Image]], dict[str, object]]:
    """Sample frames evenly across video duration using PyAV (with OpenCV fallback)."""
    sampled: list[tuple[int, float, Image.Image]] = []
    meta: dict[str, object] = {
        "fps": 25.0,
        "duration_sec": 0.0,
        "total_frames": 0,
        "width": None,
        "height": None,
        "codec": None,
        "has_audio": False,
    }

    try:
        container = av.open(str(video_path))
        try:
            if not container.streams.video:
                raise ValueError("No video stream found in file.")
            vstream = container.streams.video[0]
            meta["has_audio"] = len(container.streams.audio) > 0
            meta["width"] = int(vstream.width) if vstream.width else None
            meta["height"] = int(vstream.height) if vstream.height else None
            meta["codec"] = vstream.codec_context.name if vstream.codec_context else None

            fps = float(vstream.average_rate) if vstream.average_rate else 25.0
            if fps <= 0 or fps > 240:
                fps = 25.0
            meta["fps"] = round(fps, 2)

            if container.duration:
                dur = float(container.duration / av.time_base)
            elif vstream.duration and vstream.time_base:
                dur = float(vstream.duration * vstream.time_base)
            else:
                dur = 0.0
            est_total = int(vstream.frames or round(dur * fps))
            meta["duration_sec"] = round(dur, 2)
            meta["total_frames"] = est_total

            # Decide stride to cover whole video without exceeding max_frames
            desired = max(4, min(max_frames, int(round(dur * sample_fps)) if dur > 0 else max_frames))
            step = max(1, int(round(est_total / desired))) if est_total > 0 else max(1, int(round(fps / max(0.2, sample_fps))))

            time_base = float(vstream.time_base) if vstream.time_base else (1.0 / fps)
            idx = 0
            for frame in container.decode(vstream):
                if idx % step == 0:
                    ts = float(frame.pts * time_base) if frame.pts is not None else (idx / fps)
                    pil_img = frame.to_image().convert("RGB")
                    sampled.append((idx, round(ts, 2), pil_img))
                    if len(sampled) >= max_frames:
                        break
                idx += 1

            if meta["total_frames"] == 0:
                meta["total_frames"] = idx
            if meta["duration_sec"] == 0.0:
                meta["duration_sec"] = round(idx / fps, 2)
        finally:
            container.close()
    except Exception as exc:
        logger.warning("PyAV video decode failed (%s); falling back to OpenCV", exc)
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"Could not open video file: {exc}") from exc
        try:
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            dur = total / fps if fps > 0 else 0.0
            meta.update({"fps": round(fps, 2), "duration_sec": round(dur, 2), "total_frames": total, "width": w or None, "height": h or None})
            step = max(1, int(round(total / max_frames))) if total > 0 else max(1, int(round(fps / max(0.2, sample_fps))))
            idx = 0
            while True:
                ok, bgr = cap.read()
                if not ok:
                    break
                if idx % step == 0:
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    sampled.append((idx, round(idx / max(1.0, fps), 2), Image.fromarray(rgb)))
                    if len(sampled) >= max_frames:
                        break
                idx += 1
        finally:
            cap.release()

    if not sampled:
        raise ValueError("Could not extract any frames from video.")
    return sampled, meta


def analyze_video_file(
    analysis_id: str,
    video_path: Path,
    user_settings: SettingsPayload,
    progress_cb: Callable[[float, str], None] | None = None,
) -> tuple[
    TemporalAnalysis,
    list[ModelScore],
    list[FaceRegion],
    ImageForensicsResult,
    AudioForensicsResult | None,
    list[ModelScore],
    dict[str, str],
    str | None,
    dict[str, object],
]:
    if progress_cb:
        progress_cb(8.0, "Sampling keyframes across video timeline...")
    sampled, meta = extract_video_frames(
        video_path,
        sample_fps=user_settings.video_sample_fps,
        max_frames=user_settings.video_max_frames,
    )
    frame_images = [item[2] for item in sampled]

    if progress_cb:
        progress_cb(22.0, f"Running vision ensemble on {len(frame_images)} frames...")
    per_frame_scores = registry.predict_images_batch(frame_images, user_settings)

    # Compute motion diff & sharpness + face detections per frame
    prev_gray = None
    frame_records: list[FrameScore] = []
    face_detected_frames = 0
    best_face_crops: list[tuple[float, Image.Image, tuple[int, int, int, int], str]] = []
    model_accum: dict[str, list[ModelScore]] = {}

    for i, ((f_idx, ts, img), f_scores) in enumerate(zip(sampled, per_frame_scores)):
        if progress_cb:
            pct = 22.0 + 38.0 * ((i + 1) / len(sampled))
            progress_cb(pct, f"Analyzing frame {i + 1}/{len(sampled)} (t={ts:.1f}s)...")

        for ms in f_scores:
            model_accum.setdefault(ms.model_key, []).append(ms)

        gray = np.asarray(img.convert("L").resize((256, 256)), dtype=np.float32)
        sharpness = float(np.var(cv2.Laplacian(gray, cv2.CV_32F)))
        motion_diff = None
        if prev_gray is not None:
            motion_diff = round(float(np.mean(np.abs(gray - prev_gray))), 2)
        prev_gray = gray

        frame_fp = _weighted_fake(f_scores)
        faces_found = face_detector.detect(img, max_faces=3) if user_settings.analyze_faces else []
        face_fp: float | None = None
        if faces_found:
            face_detected_frames += 1
            # Score primary face crop for the frame using fast ensemble subset or full ensemble
            primary = faces_found[0]
            face_scores = registry.predict_image(primary.crop, user_settings)
            face_fp = round(_weighted_fake(face_scores), 4)
            best_face_crops.append((face_fp, primary.crop, primary.bbox, primary.detector))

        # Blend full-frame and face-crop risk when a face is present
        blended_fp = round((0.55 * frame_fp + 0.45 * face_fp), 4) if face_fp is not None else round(frame_fp, 4)

        frame_records.append(
            FrameScore(
                frame_index=f_idx,
                timestamp_sec=ts,
                fake_probability=blended_fp,
                face_detected=bool(faces_found),
                face_count=len(faces_found),
                face_fake_probability=face_fp,
                model_probs={ms.short_name: ms.fake_probability for ms in f_scores if ms.error is None},
                sharpness=round(sharpness, 1),
                motion_diff=motion_diff,
            )
        )

    # Aggregate model scores across all sampled frames
    agg_model_scores: list[ModelScore] = []
    for _mk, ms_list in model_accum.items():
        valid = [m for m in ms_list if m.error is None]
        if valid:
            avg_fp = float(np.mean([m.fake_probability for m in valid]))
            avg_rp = float(np.mean([m.real_probability for m in valid]))
            ref = valid[0]
            agg_model_scores.append(
                ModelScore(
                    model_key=ref.model_key,
                    hf_id=ref.hf_id,
                    display_name=ref.display_name,
                    short_name=ref.short_name,
                    architecture=ref.architecture,
                    modality="image",
                    weight=ref.weight,
                    fake_probability=round(avg_fp, 4),
                    real_probability=round(avg_rp, 4),
                    predicted_label="Fake" if avg_fp >= 0.5 else "Real",
                    latency_ms=int(sum(m.latency_ms for m in valid)),
                    device=ref.device,
                    raw_labels={"Fake": round(avg_fp, 4), "Real": round(avg_rp, 4)},
                )
            )

    # Pick highest-risk frame as hero evidence frame for ELA / FFT / Noise / Saliency
    peak_idx = int(np.argmax([fr.fake_probability for fr in frame_records]))
    peak_frame_img = frame_images[peak_idx]
    peak_fr = frame_records[peak_idx]

    if progress_cb:
        progress_cb(66.0, "Running forensic maps & saliency on peak-risk keyframe...")
    artifacts: dict[str, str] = {}
    artifacts["original"] = save_artifact_bytes(analysis_id, "original.jpg", _encode_jpeg(peak_frame_img))

    # Save annotated peak frame if it has faces
    peak_faces = face_detector.detect(peak_frame_img, max_faces=4) if user_settings.analyze_faces else []
    face_regions: list[FaceRegion] = []
    if peak_faces:
        annotated_pairs: list[tuple[tuple[int, int, int, int], float | None]] = []
        for idx, df in enumerate(peak_faces[:4]):
            fc_scores = registry.predict_image(df.crop, user_settings)
            fc_prob = round(_weighted_fake(fc_scores), 4)
            crop_file = save_artifact_bytes(analysis_id, f"face_{idx}.jpg", _encode_jpeg(df.crop, max_side=360))
            face_regions.append(
                FaceRegion(
                    index=idx,
                    bbox=df.bbox,
                    detector=df.detector,
                    crop_artifact=crop_file,
                    fake_probability=fc_prob,
                    model_scores=fc_scores,
                )
            )
            annotated_pairs.append((df.bbox, fc_prob))
        annotated_img = draw_face_annotations(peak_frame_img, annotated_pairs)
        artifacts["annotated"] = save_artifact_bytes(analysis_id, "annotated.jpg", _encode_jpeg(annotated_img))

    # Save up to 6 keyframe thumbnails evenly spaced + peak frame
    selected_indices = sorted(
        set(
            list(np.linspace(0, len(frame_records) - 1, min(6, len(frame_records))).astype(int))
            + [peak_idx]
        )
    )
    for k_i in selected_indices:
        fname = f"keyframe_{k_i}.jpg"
        save_artifact_bytes(analysis_id, fname, _encode_jpeg(frame_images[k_i], max_side=480, quality=80))
        frame_records[k_i].keyframe_artifact = fname

    img_forensics = analyze_image_forensics(analysis_id, peak_frame_img, save_maps=True)
    artifacts.update(img_forensics.artifacts)

    # Render temporal manipulation chart PNG for both web UI, Gradio Space, and PDF report
    try:
        chart_bytes = render_temporal_chart_png(
            frame_records,
            fake_threshold=user_settings.fake_threshold,
            susp_threshold=user_settings.suspicious_threshold,
        )
        artifacts["timeline"] = save_artifact_bytes(analysis_id, "timeline.png", chart_bytes)
    except Exception as exc:
        logger.warning("Temporal chart render skipped: %s", exc)

    saliency_method = None
    if user_settings.enable_saliency:
        sal_file, saliency_method = generate_saliency_map(analysis_id, peak_frame_img)
        if sal_file:
            artifacts["heatmap"] = sal_file

    # Optional audio deepfake track extraction & scoring
    audio_forensics: AudioForensicsResult | None = None
    audio_model_scores: list[ModelScore] = []
    if user_settings.analyze_video_audio and meta.get("has_audio"):
        try:
            if progress_cb:
                progress_cb(78.0, "Extracting & analyzing embedded audio track...")
            audio_forensics, audio_model_scores = analyze_audio_file(
                analysis_id, video_path, user_settings, progress_cb=None, save_visuals=True
            )
            artifacts.update(audio_forensics.artifacts)
        except Exception as exc:
            logger.warning("Video audio analysis skipped: %s", exc)

    # Temporal summary stats
    probs_arr = np.array([fr.fake_probability for fr in frame_records], dtype=np.float32)
    flicker = float(np.mean(np.abs(np.diff(probs_arr)))) if probs_arr.size > 1 else 0.0
    temporal = TemporalAnalysis(
        frames_sampled=len(frame_records),
        total_frames_estimate=int(meta.get("total_frames") or len(frame_records)),
        source_fps=float(meta.get("fps") or 25.0),
        duration_sec=float(meta.get("duration_sec") or 0.0),
        faces_detected_frames=face_detected_frames,
        mean_fake_prob=round(float(np.mean(probs_arr)), 4),
        max_fake_prob=round(float(np.max(probs_arr)), 4),
        p90_fake_prob=round(float(np.percentile(probs_arr, 90)), 4),
        std_fake_prob=round(float(np.std(probs_arr)), 4),
        fake_frame_ratio=round(float(np.mean(probs_arr >= user_settings.fake_threshold)), 4),
        temporal_flicker_score=round(flicker, 4),
        peak_timestamp_sec=peak_fr.timestamp_sec,
        frames=frame_records,
    )

    return (
        temporal,
        agg_model_scores,
        face_regions,
        img_forensics,
        audio_forensics,
        audio_model_scores,
        artifacts,
        saliency_method,
        meta,
    )
