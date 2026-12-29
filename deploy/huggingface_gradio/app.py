"""VeriLens AI v2.0 — Calm, precise multimodal deepfake forensics (Hugging Face Spaces / ZeroGPU).

Aligned with AGENTS.md design rules:
- Single light/dark token palette (IBM Plex Sans, IBM Plex Mono for hashes/code only)
- Flat 6px-radius borders; zero gradients, glow, glassmorphism, or all-caps eyebrows
- Honest probabilistic verdicts: Likely fake / Likely real / Uncertain + explicit estimate disclaimer
- 4 default vision models + 3 default audio models (AST-ASVspoof5, XLSR-53, Wav2Vec2-v2)
- Tabs: Image, Video, Audio, How it works, Models, API & docs
- Security: MAX_IMAGE_PIXELS bomb cap, pre-read size limits, Pillow verify(), html.escape(), 30-min /tmp cleanup
"""

from __future__ import annotations

import base64
import html
import inspect
import io
import mimetypes
import os
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("VERILENS_DATA_DIR", "/tmp/verilens_data")
os.environ.setdefault("VERILENS_ARTIFACTS_DIR", "/tmp/verilens_data/artifacts")
os.environ.setdefault("VERILENS_DB_PATH", "/tmp/verilens_data/verilens.db")

ROOT = Path(__file__).resolve().parent
BACKEND_DIR = ROOT / "backend"
if BACKEND_DIR.exists():
    sys.path.insert(0, str(BACKEND_DIR))
else:
    sys.path.insert(0, str(ROOT.parents[1] / "backend"))

import gradio as gr  # noqa: E402
import torch  # noqa: E402
from PIL import Image, UnidentifiedImageError  # noqa: E402

Image.MAX_IMAGE_PIXELS = 25_000_000

try:
    import spaces  # type: ignore

    def _gpu_decorator(seconds: int):
        return spaces.GPU(duration=seconds)
except Exception:
    def _gpu_decorator(_seconds: int):
        def _wrap(fn):
            return fn
        return _wrap

from app.core.config import (  # noqa: E402
    ALLOWED_AUDIO_EXTENSIONS,
    ALLOWED_IMAGE_EXTENSIONS,
    ALLOWED_VIDEO_EXTENSIONS,
    MODEL_SPECS,
    settings,
)
from app.db.database import SessionLocal, init_db  # noqa: E402
from app.services.model_registry import registry  # noqa: E402
from app.services.pdf_report import build_forensic_pdf  # noqa: E402
from app.services.pipeline import (  # noqa: E402
    run_audio_analysis,
    run_image_analysis,
    run_video_analysis,
)
from app.services.settings_service import default_settings_payload  # noqa: E402
from app.services.storage import artifact_path  # noqa: E402

MAX_IMAGE_BYTES = 15 * 1024 * 1024
MAX_AUDIO_BYTES = 40 * 1024 * 1024
MAX_VIDEO_BYTES = 80 * 1024 * 1024
SAMPLE_IMAGE_PATH = ROOT / "sample" / "sample_portrait.jpg"
NON_COMMERCIAL_RE = re.compile(r"nc|non-commercial", re.IGNORECASE)
ESTIMATE_NOTE = "Higher means more signs of manipulation. It is not proof."
METADATA_NOTE = "Missing metadata is not evidence of fakery. Messaging apps and social platforms routinely strip EXIF tags."

settings.ensure_dirs()
init_db()


def _sync_device() -> None:
    if torch.cuda.is_available() and registry.device.type != "cuda":
        registry.device = torch.device("cuda:0")
        registry.gpu_name = torch.cuda.get_device_name(0)


def _cleanup_old_temp_files(max_age_sec: int = 1800) -> None:
    cutoff = time.time() - max_age_sec
    try:
        art_root = settings.artifacts_dir
        if art_root.exists():
            for child in art_root.iterdir():
                try:
                    if child.stat().st_mtime < cutoff:
                        shutil.rmtree(child, ignore_errors=True)
                except OSError:
                    pass
        tmp_dir = Path(tempfile.gettempdir())
        for pdf in tmp_dir.glob("verilens_*.pdf"):
            try:
                if pdf.stat().st_mtime < cutoff:
                    pdf.unlink(missing_ok=True)
            except OSError:
                pass
    except Exception:
        pass


def _extract_path(file_input) -> Path | None:
    if not file_input:
        return None
    if isinstance(file_input, dict):
        val = file_input.get("path") or file_input.get("video") or file_input.get("name")
        return Path(val) if val else None
    return Path(str(file_input))


def _validate_file(path: Path | None, allowed_exts: set[str], max_bytes: int, kind: str) -> bytes:
    if not path or not path.exists() or not path.is_file():
        raise gr.Error(f"Please upload a {kind} file first.")
    ext = path.suffix.lower()
    if ext not in allowed_exts:
        raise gr.Error(f"Unsupported {kind} format ({ext or 'unknown'}).")
    size = path.stat().st_size
    if size <= 0:
        raise gr.Error(f"Uploaded {kind} file is empty.")
    if size > max_bytes:
        raise gr.Error(f"{kind.capitalize()} exceeds {max_bytes // (1024 * 1024)} MB limit.")
    data = path.read_bytes()
    if kind == "image":
        try:
            with Image.open(path) as im:
                im.verify()
        except Image.DecompressionBombError as exc:
            raise gr.Error("Image dimensions exceed safe pixel limits.") from exc
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise gr.Error("Uploaded file is not a valid image.") from exc
    return data


def _load_artifact_image(analysis_id: str, url: str | None) -> Image.Image | None:
    if not url:
        return None
    fname = url.rsplit("/", 1)[-1]
    try:
        p = artifact_path(analysis_id, fname)
        if p.exists():
            return Image.open(p).convert("RGB")
    except Exception:
        return None
    return None


def _save_pdf_temp(analysis) -> str:
    pdf_bytes = build_forensic_pdf(analysis)
    fd, path = tempfile.mkstemp(prefix=f"verilens_{analysis.id[:8]}_", suffix=".pdf")
    with os.fdopen(fd, "wb") as f:
        f.write(pdf_bytes)
    return path


def _artifact_to_data_url(analysis_id: str, url: str | None, max_side: int = 960) -> str | None:
    if not url:
        return None
    if url.startswith("data:"):
        return url
    fname = url.rsplit("/", 1)[-1]
    try:
        p = artifact_path(analysis_id, fname)
        if not p.exists():
            return None
        with Image.open(p) as im:
            rgb = im.convert("RGB")
            w, h = rgb.size
            if max(w, h) > max_side:
                scale = max_side / max(w, h)
                rgb = rgb.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            rgb.save(buf, format="JPEG", quality=84, optimize=True)
            encoded = base64.b64encode(buf.getvalue()).decode("ascii")
            return f"data:image/jpeg;base64,{encoded}"
    except Exception:
        return None


def _serialize_analysis_for_api(res) -> dict:
    """Return AnalysisResponse-shaped dict with inline data-URL images for static React clients."""
    data = res.model_dump(mode="json")
    aid = res.id
    artifacts = {}
    for key, url in (res.artifacts or {}).items():
        data_url = _artifact_to_data_url(aid, url, max_side=1024)
        if data_url:
            artifacts[key] = data_url
    data["artifacts"] = artifacts
    data["thumbnail_url"] = (
        artifacts.get("original")
        or artifacts.get("spectrogram")
        or _artifact_to_data_url(aid, res.thumbnail_url, max_side=360)
    )
    if data.get("faces"):
        for fc in data["faces"]:
            if fc.get("crop_artifact"):
                fc["crop_artifact"] = _artifact_to_data_url(aid, fc["crop_artifact"], max_side=280)
    if data.get("temporal") and data["temporal"].get("frames"):
        for fr in data["temporal"]["frames"]:
            if fr.get("keyframe_artifact"):
                fr["keyframe_artifact"] = _artifact_to_data_url(aid, fr["keyframe_artifact"], max_side=420)
    if data.get("audio_forensics") and data["audio_forensics"].get("artifacts"):
        a_arts = {}
        for k, u in data["audio_forensics"]["artifacts"].items():
            du = _artifact_to_data_url(aid, u, max_side=1024)
            if du:
                a_arts[k] = du
        data["audio_forensics"]["artifacts"] = a_arts
    if data.get("image_forensics") and data["image_forensics"].get("artifacts"):
        i_arts = {}
        for k, u in data["image_forensics"]["artifacts"].items():
            du = _artifact_to_data_url(aid, u, max_side=960)
            if du:
                i_arts[k] = du
        data["image_forensics"]["artifacts"] = i_arts
    return data


def api_health():
    return {
        "status": "ok",
        "version": settings.app_version,
        "device": "cuda:0" if torch.cuda.is_available() else "cpu",
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "ZeroGPU (on-demand)",
        "gpu_memory_gb": None,
        "cuda_available": bool(torch.cuda.is_available()),
        "loaded_models": registry.list_loaded_keys(),
        "total_scans": 0,
        "ffmpeg_via_pyav": True,
    }


def api_list_models():
    cfg = default_settings_payload()
    return [m.model_dump(mode="json") for m in registry.describe_models(cfg)]


@_gpu_decorator(30)
def api_analyze_image(file_path: str | None, enable_saliency: bool = True, enable_faces: bool = True):
    _cleanup_old_temp_files()
    _sync_device()
    p = _extract_path(file_path)
    raw = _validate_file(p, ALLOWED_IMAGE_EXTENSIONS, MAX_IMAGE_BYTES, "image")
    cfg = default_settings_payload().model_copy(
        update={"enable_saliency": bool(enable_saliency), "analyze_faces": bool(enable_faces)}
    )
    mime = mimetypes.guess_type(p.name)[0] or "image/jpeg"
    db = SessionLocal()
    try:
        res = run_image_analysis(
            db, raw_bytes=raw, filename=p.name, mime_type=mime, user_settings=cfg, persist=False
        )
    finally:
        db.close()
    payload = _serialize_analysis_for_api(res)
    pdf_path = _save_pdf_temp(res)
    return payload, pdf_path


@_gpu_decorator(75)
def api_analyze_video(file_path: str | None, max_frames: int = 10, check_audio: bool = True):
    _cleanup_old_temp_files()
    _sync_device()
    p = _extract_path(file_path)
    raw = _validate_file(p, ALLOWED_VIDEO_EXTENSIONS, MAX_VIDEO_BYTES, "video")
    cfg = default_settings_payload().model_copy(
        update={"video_max_frames": max(4, min(24, int(max_frames))), "analyze_video_audio": bool(check_audio)}
    )
    mime = mimetypes.guess_type(p.name)[0] or "video/mp4"
    db = SessionLocal()
    try:
        res = run_video_analysis(
            db, raw_bytes=raw, filename=p.name, mime_type=mime, user_settings=cfg
        )
    finally:
        db.close()
    payload = _serialize_analysis_for_api(res)
    pdf_path = _save_pdf_temp(res)
    return payload, pdf_path


@_gpu_decorator(45)
def api_analyze_audio(file_path: str | None):
    _cleanup_old_temp_files()
    _sync_device()
    p = _extract_path(file_path)
    raw = _validate_file(p, ALLOWED_AUDIO_EXTENSIONS, MAX_AUDIO_BYTES, "audio")
    cfg = default_settings_payload()
    mime = mimetypes.guess_type(p.name)[0] or "audio/wav"
    db = SessionLocal()
    try:
        res = run_audio_analysis(
            db, raw_bytes=raw, filename=p.name, mime_type=mime, user_settings=cfg
        )
    finally:
        db.close()
    payload = _serialize_analysis_for_api(res)
    pdf_path = _save_pdf_temp(res)
    return payload, pdf_path


def _verdict_meta(verdict: str) -> tuple[str, str]:
    """Return (sentence-case label, CSS tone class)."""
    if verdict == "Authentic":
        return "Likely real", "real"
    if verdict == "Likely Manipulated":
        return "Likely fake", "fake"
    if verdict == "Suspicious":
        return "Uncertain (elevated risk)", "uncertain"
    return "Uncertain", "uncertain"


def _tone_for_score(prob: float) -> str:
    if prob >= 0.55:
        return "fake"
    if prob >= 0.35:
        return "uncertain"
    return "real"


def _render_verdict_panel(res) -> str:
    """Strictly single-line unindented HTML so Markdown never treats it as a code block."""
    label, tone = _verdict_meta(res.verdict)
    risk_pct = max(0.0, min(100.0, res.fake_probability * 100.0))

    all_models = list(res.model_scores) + list(res.audio_model_scores)
    valid_models = [m for m in all_models if not m.error]
    failed_models = [m for m in all_models if m.error]
    primary_fake = res.fake_probability >= 0.5
    agree_count = sum(1 for m in valid_models if (m.fake_probability >= 0.5) == primary_fake)

    agree_text = (
        f"{agree_count} of {len(valid_models)} agree"
        if valid_models
        else "No model returned a score"
    )

    bars_html = ""
    for m in valid_models:
        mpct = max(0.0, min(100.0, m.fake_probability * 100.0))
        mtone = _tone_for_score(m.fake_probability)
        mod_label = "Audio" if m.modality == "audio" else "Vision"
        bars_html += (
            f'<div class="vl-bar-row">'
            f'<div class="vl-bar-head">'
            f'<span><strong>{html.escape(m.short_name)}</strong> <span class="vl-muted">{mod_label}</span></span>'
            f'<span class="vl-tab vl-tone-{mtone}">{mpct:.1f}%</span>'
            f'</div>'
            f'<div class="vl-bar-track"><div class="vl-bar-fill vl-fill-{mtone}" style="width:{0 if mpct == 0 else max(2.0, mpct):.1f}%;"></div></div>'
            f'</div>'
        )

    failed_html = ""
    if failed_models:
        items = "".join(
            f'<li class="vl-tone-fake">{html.escape(m.display_name)}: {html.escape(str(m.error))}</li>'
            for m in failed_models
        )
        failed_html = f'<div class="vl-vp-section"><div class="vl-vp-h">Failed models</div><ul class="vl-list">{items}</ul></div>'

    warnings = [f for f in res.findings if f.severity in {"high", "medium"}][:4]
    warn_html = ""
    if warnings:
        items = "".join(
            f'<li><strong>{html.escape(w.title)}.</strong> {html.escape(w.detail)}</li>'
            for w in warnings
        )
        warn_html = f'<div class="vl-vp-section"><div class="vl-vp-h">Warnings</div><ul class="vl-list">{items}</ul></div>'

    meta = res.metadata
    c2pa_note = (
        "JUMBF / C2PA header bytes found (hint only, not cryptographic verification)."
        if meta and meta.has_c2pa_hint
        else "No C2PA header bytes found."
    )
    meta_bits = (
        f'<div class="vl-vp-section vl-vp-meta">'
        f'<div><span class="vl-muted">C2PA:</span> {html.escape(c2pa_note)}</div>'
        f'<div><span class="vl-muted">SHA-256:</span> <code class="vl-mono">{html.escape(res.sha256_hash)}</code></div>'
        f'<div class="vl-muted" style="margin-top:4px;">{html.escape(METADATA_NOTE)}</div>'
        f'</div>'
    )

    bars_content = bars_html or '<span class="vl-muted">None</span>'
    return (
        f'<div class="vl-panel">'
        f'<div class="vl-vp-top">'
        f'<span class="vl-badge vl-badge-{tone}">{html.escape(label)}</span>'
        f'<span class="vl-muted vl-tab">{res.processing_ms} ms</span>'
        f'</div>'
        f'<div class="vl-vp-score">'
        f'<span class="vl-vp-num vl-tab vl-tone-{tone}">{risk_pct:.1f}%</span>'
        f'<span class="vl-muted">risk score</span>'
        f'</div>'
        f'<p class="vl-vp-note">{html.escape(ESTIMATE_NOTE)}</p>'
        f'<hr class="vl-hr"/>'
        f'<div class="vl-vp-row"><span class="vl-muted">Model agreement</span><strong class="vl-tab">{html.escape(agree_text)}</strong></div>'
        f'<div class="vl-vp-section"><div class="vl-vp-h">Model scores</div>{bars_content}</div>'
        f'{failed_html}'
        f'{warn_html}'
        f'{meta_bits}'
        f'</div>'
    )


def _format_details_md(res) -> str:
    lines: list[str] = []
    if res.temporal:
        t = res.temporal
        lines.append(
            f"**Temporal summary:** {t.frames_sampled} frames sampled · "
            f"{t.faces_detected_frames} with faces · Mean {t.mean_fake_prob * 100:.1f}% · "
            f"P90 {t.p90_fake_prob * 100:.1f}% · Peak {t.max_fake_prob * 100:.1f}% at {t.peak_timestamp_sec:.1f}s · "
            f"Flicker {t.temporal_flicker_score:.3f}"
        )
        lines.append("")

    if res.image_forensics and res.image_forensics.indicators:
        lines.append("### Signal checks")
        lines.append("| Check | Value | Status | Interpretation |")
        lines.append("| --- | ---: | --- | --- |")
        for ind in res.image_forensics.indicators:
            val_txt = f"{ind.value} {ind.unit}".strip()
            lines.append(f"| {ind.name} | `{val_txt}` | {ind.status.capitalize()} | {ind.interpretation} |")
        lines.append("")

    if res.audio_forensics and res.audio_forensics.indicators:
        lines.append("### Acoustic checks")
        lines.append("| Check | Value | Status | Interpretation |")
        lines.append("| --- | ---: | --- | --- |")
        for ind in res.audio_forensics.indicators:
            val_txt = f"{ind.value} {ind.unit}".strip()
            lines.append(f"| {ind.name} | `{val_txt}` | {ind.status.capitalize()} | {ind.interpretation} |")
        lines.append("")

    if res.metadata and res.metadata.exif_tags:
        lines.append("### Metadata / EXIF")
        lines.append(METADATA_NOTE)
        lines.append("")
        lines.append("| Field | Value |")
        lines.append("| --- | --- |")
        for k, v in list(res.metadata.exif_tags.items())[:30]:
            lines.append(f"| {k} | {str(v).replace('|', '/')} |")
        lines.append("")

    if res.findings:
        lines.append("### Findings")
        for f in res.findings:
            lines.append(f"- **{f.title}** ({f.source}) — {f.detail}")

    return "\n".join(lines) or "No extra technical details recorded."


def _empty_panel_html(title: str, note: str) -> str:
    return (
        f'<div class="vl-panel">'
        f'<div class="vl-vp-h">{html.escape(title)}</div>'
        f'<p class="vl-vp-note" style="margin-top:8px;">{html.escape(note)}</p>'
        f'<hr class="vl-hr"/>'
        f'<p class="vl-vp-note">{html.escape(ESTIMATE_NOTE)}</p>'
        f'</div>'
    )


def _load_sample_image():
    if SAMPLE_IMAGE_PATH.exists():
        return str(SAMPLE_IMAGE_PATH)
    raise gr.Error("Sample image is not bundled in this deployment.")


@_gpu_decorator(30)
def analyze_image_ui(file_path: str | None, enable_saliency: bool, enable_faces: bool):
    _cleanup_old_temp_files()
    _sync_device()
    p = _extract_path(file_path)
    raw = _validate_file(p, ALLOWED_IMAGE_EXTENSIONS, MAX_IMAGE_BYTES, "image")
    cfg = default_settings_payload().model_copy(
        update={"enable_saliency": bool(enable_saliency), "analyze_faces": bool(enable_faces)}
    )
    db = SessionLocal()
    try:
        res = run_image_analysis(
            db, raw_bytes=raw, filename=p.name, mime_type="image/jpeg", user_settings=cfg, persist=False
        )
    finally:
        db.close()

    panel = _render_verdict_panel(res)
    md = _format_details_md(res)
    orig = _load_artifact_image(res.id, res.artifacts.get("original"))
    faces = _load_artifact_image(res.id, res.artifacts.get("annotated")) or orig
    heatmap = _load_artifact_image(res.id, res.artifacts.get("heatmap"))
    ela = _load_artifact_image(res.id, res.artifacts.get("ela"))
    fft = _load_artifact_image(res.id, res.artifacts.get("fft"))
    noise = _load_artifact_image(res.id, res.artifacts.get("noise"))
    pdf_path = _save_pdf_temp(res)
    return (
        gr.update(visible=False),
        gr.update(visible=True),
        panel,
        pdf_path,
        md,
        orig,
        faces,
        heatmap,
        ela,
        fft,
        noise,
    )


@_gpu_decorator(75)
def analyze_video_ui(file_path: str | None, max_frames: int, check_audio: bool):
    _cleanup_old_temp_files()
    _sync_device()
    p = _extract_path(file_path)
    raw = _validate_file(p, ALLOWED_VIDEO_EXTENSIONS, MAX_VIDEO_BYTES, "video")
    cfg = default_settings_payload().model_copy(
        update={"video_max_frames": int(max_frames), "analyze_video_audio": bool(check_audio)}
    )
    db = SessionLocal()
    try:
        res = run_video_analysis(
            db, raw_bytes=raw, filename=p.name, mime_type="video/mp4", user_settings=cfg
        )
    finally:
        db.close()

    panel = _render_verdict_panel(res)
    md = _format_details_md(res)
    keyframes = []
    if res.temporal:
        for kf in res.temporal.frames:
            if kf.keyframe_artifact:
                im = _load_artifact_image(res.id, kf.keyframe_artifact)
                if im is not None:
                    keyframes.append((im, f"{kf.timestamp_sec:.1f}s · {kf.fake_probability * 100:.0f}% risk"))

    timeline = _load_artifact_image(res.id, res.artifacts.get("timeline"))
    annotated = _load_artifact_image(res.id, res.artifacts.get("annotated")) or _load_artifact_image(
        res.id, res.artifacts.get("original")
    )
    heatmap = _load_artifact_image(res.id, res.artifacts.get("heatmap"))
    spec = _load_artifact_image(res.id, res.artifacts.get("spectrogram"))
    pdf_path = _save_pdf_temp(res)
    return (
        gr.update(visible=False),
        gr.update(visible=True),
        panel,
        pdf_path,
        md,
        timeline,
        annotated,
        heatmap,
        spec,
        keyframes,
    )


@_gpu_decorator(45)
def analyze_audio_ui(file_path: str | None):
    _cleanup_old_temp_files()
    _sync_device()
    p = _extract_path(file_path)
    raw = _validate_file(p, ALLOWED_AUDIO_EXTENSIONS, MAX_AUDIO_BYTES, "audio")
    cfg = default_settings_payload()
    db = SessionLocal()
    try:
        res = run_audio_analysis(
            db, raw_bytes=raw, filename=p.name, mime_type="audio/wav", user_settings=cfg
        )
    finally:
        db.close()

    panel = _render_verdict_panel(res)
    md = _format_details_md(res)
    spec = _load_artifact_image(res.id, res.artifacts.get("spectrogram"))
    wave = _load_artifact_image(res.id, res.artifacts.get("waveform"))
    pdf_path = _save_pdf_temp(res)
    return (
        gr.update(visible=False),
        gr.update(visible=True),
        panel,
        pdf_path,
        md,
        spec,
        wave,
    )


# Computed directly from MODEL_SPECS (never hand-typed)
_ALL_SPECS = list(MODEL_SPECS.values())
_TOTAL_MODELS = len(_ALL_SPECS)
_VISION_MODELS = sum(1 for s in _ALL_SPECS if s.modality == "image")
_AUDIO_MODELS = sum(1 for s in _ALL_SPECS if s.modality == "audio")
_DEFAULT_MODELS = sum(1 for s in _ALL_SPECS if s.default_enabled)
_NON_COMM_MODELS = sum(1 for s in _ALL_SPECS if NON_COMMERCIAL_RE.search(s.license))

model_rows = [
    [
        s.display_name,
        "Image / video" if s.modality == "image" else "Audio",
        s.architecture,
        f"{s.size_mb:.1f} MB",
        f"{s.license} (non-commercial)" if NON_COMMERCIAL_RE.search(s.license) else s.license,
        "Default" if s.default_enabled else "Optional",
    ]
    for s in _ALL_SPECS
]

CUSTOM_CSS = """
:root {
  --bg: #F3F5F7;
  --surface: #FFFFFF;
  --border: #D9DFE5;
  --text: #16202A;
  --muted: #566573;
  --accent: #2447D8;
  --accent-contrast: #FFFFFF;
  --accent-tint: #EEF2FD;
  --fake: #C0262D;
  --fake-tint: #FCECEE;
  --real: #17734A;
  --real-tint: #E9F5EF;
  --uncertain: #9A5B00;
  --uncertain-tint: #FBF3E4;
  --stage: #10151B;
  --stage-border: #2A343F;
  --stage-text: #E8EDF2;
  --stage-muted: #9AA8B6;
  --radius: 6px;
}

@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    --bg: #0F141A;
    --surface: #171E26;
    --border: #2A343F;
    --text: #E8EDF2;
    --muted: #9AA8B6;
    --accent: #7C93FF;
    --accent-contrast: #0F141A;
    --accent-tint: #1E2740;
    --fake: #FF7B80;
    --fake-tint: #311D21;
    --real: #4FC08D;
    --real-tint: #162B24;
    --uncertain: #E5A84B;
    --uncertain-tint: #2D2518;
  }
}

:root[data-theme="dark"] {
  --bg: #0F141A;
  --surface: #171E26;
  --border: #2A343F;
  --text: #E8EDF2;
  --muted: #9AA8B6;
  --accent: #7C93FF;
  --accent-contrast: #0F141A;
  --accent-tint: #1E2740;
  --fake: #FF7B80;
  --fake-tint: #311D21;
  --real: #4FC08D;
  --real-tint: #162B24;
  --uncertain: #E5A84B;
  --uncertain-tint: #2D2518;
}

html, body, .gradio-container {
  background: var(--bg) !important;
  color: var(--text) !important;
  font-family: 'IBM Plex Sans', system-ui, -apple-system, sans-serif !important;
  font-size: 15px !important;
}

.gradio-container {
  max-width: 1180px !important;
  width: 100% !important;
  margin: 0 auto !important;
  padding: 20px 24px 48px 24px !important;
}

footer { display: none !important; }

/* Remove blanket double-borders around Gradio structural wrappers */
.gr-group, .gr-row, .gr-column, .contain, .gradio-container > .main {
  background: transparent !important;
  border: 0 !important;
  box-shadow: none !important;
}
.block.padded {
  background: transparent !important;
  border: 0 !important;
  padding: 0 !important;
  box-shadow: none !important;
}
.gr-box, .gr-panel, .gr-form, .form {
  background: var(--surface) !important;
  border-color: var(--border) !important;
  border-radius: var(--radius) !important;
  box-shadow: none !important;
  color: var(--text) !important;
}

/* Remove nested panel feel inside tabs */
.tabitem {
  border: 0 !important;
  background: transparent !important;
  padding: 16px 0 0 0 !important;
}

[role="tablist"], .tab-nav {
  border-bottom: 1px solid var(--border) !important;
  background: transparent !important;
  gap: 4px !important;
}

[role="tablist"] button {
  background: transparent !important;
  color: var(--muted) !important;
  border: 0 !important;
  border-bottom: 2px solid transparent !important;
  border-radius: 0 !important;
  padding: 10px 14px !important;
  font-weight: 500 !important;
  font-size: 14px !important;
  box-shadow: none !important;
}

[role="tablist"] button:hover { color: var(--text) !important; }
[role="tablist"] button[aria-selected="true"],
[role="tablist"] button.selected {
  color: var(--text) !important;
  border-bottom: 2px solid var(--accent) !important;
}

button.primary, button.lg.primary {
  background: var(--accent) !important;
  color: var(--accent-contrast) !important;
  border: 1px solid var(--accent) !important;
  border-radius: var(--radius) !important;
  font-weight: 500 !important;
  box-shadow: none !important;
}

button.secondary {
  background: var(--surface) !important;
  color: var(--text) !important;
  border: 1px solid var(--border) !important;
  border-radius: var(--radius) !important;
  box-shadow: none !important;
}

.vl-header-bar {
  border-bottom: 1px solid var(--border);
  padding: 8px 0 16px 0;
  margin-bottom: 8px;
}

.vl-brand {
  display: flex;
  align-items: center;
  gap: 10px;
}

.vl-brand-mark {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 28px;
  height: 28px;
  border-radius: var(--radius);
  background: var(--accent);
  color: var(--accent-contrast);
  flex-shrink: 0;
}

.vl-brand-name {
  font-size: 15px;
  font-weight: 600;
  color: var(--text) !important;
}

.vl-hero-row {
  padding: 16px 0 8px 0;
}

.vl-hero-h1 {
  margin: 0 !important;
  font-size: clamp(1.75rem, 3.2vw, 2.5rem) !important;
  font-weight: 600 !important;
  line-height: 1.15 !important;
  letter-spacing: -0.02em;
  color: var(--text) !important;
}

.vl-hero-sub {
  margin: 8px 0 0 0 !important;
  font-size: 16px !important;
  line-height: 1.5 !important;
  color: var(--muted) !important;
  max-width: 720px;
}

/* Verdict panel */
.vl-panel {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 20px;
}

.vl-vp-top {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
}

.vl-badge {
  display: inline-flex;
  align-items: center;
  padding: 2px 8px;
  border-radius: var(--radius);
  font-size: 13px;
  font-weight: 500;
  border: 1px solid var(--border);
}

.vl-badge-fake { border-color: var(--fake); background: var(--fake-tint); color: var(--fake) !important; }
.vl-badge-real { border-color: var(--real); background: var(--real-tint); color: var(--real) !important; }
.vl-badge-uncertain { border-color: var(--uncertain); background: var(--uncertain-tint); color: var(--uncertain) !important; }

.vl-vp-score {
  display: flex;
  align-items: baseline;
  gap: 8px;
  margin-top: 12px;
}

.vl-vp-num { font-size: 32px; font-weight: 600; line-height: 1; }
.vl-vp-note { font-size: 13px; color: var(--muted) !important; margin: 6px 0 0 0 !important; line-height: 1.45; }
.vl-hr { border: 0; border-top: 1px solid var(--border); margin: 16px 0; }
.vl-vp-row { display: flex; justify-content: space-between; font-size: 14px; color: var(--text) !important; }
.vl-vp-section { margin-top: 14px; }
.vl-vp-h { font-size: 14px; font-weight: 600; color: var(--text) !important; margin-bottom: 8px; }
.vl-vp-meta { font-size: 12px; line-height: 1.5; color: var(--text) !important; word-break: break-all; }

.vl-bar-row { margin-bottom: 10px; }
.vl-bar-head { display: flex; justify-content: space-between; font-size: 13px; margin-bottom: 4px; color: var(--text) !important; }
.vl-bar-track { height: 6px; width: 100%; border-radius: 6px; background: var(--bg); border: 1px solid var(--border); overflow: hidden; }
.vl-bar-fill { height: 100%; }
.vl-fill-fake { background: var(--fake); }
.vl-fill-real { background: var(--real); }
.vl-fill-uncertain { background: var(--uncertain); }

.vl-tone-fake { color: var(--fake) !important; }
.vl-tone-real { color: var(--real) !important; }
.vl-tone-uncertain { color: var(--uncertain) !important; }
.vl-muted { color: var(--muted) !important; }
.vl-tab { font-variant-numeric: tabular-nums lining-nums; }
.vl-mono { font-family: 'IBM Plex Mono', ui-monospace, monospace !important; font-size: 12px; }

.vl-list { margin: 0; padding-left: 18px; font-size: 13px; color: var(--muted) !important; line-height: 1.5; }
.vl-list li { margin-bottom: 4px; }
.vl-list strong { color: var(--text) !important; }

/* Dark stage for visual evidence (both themes) */
.vl-stage-wrap {
  background: var(--stage) !important;
  border: 1px solid var(--stage-border) !important;
  border-radius: var(--radius) !important;
  padding: 12px !important;
}
.vl-stage-wrap .block {
  background: var(--stage) !important;
  border-color: var(--stage-border) !important;
  color: var(--stage-text) !important;
}
.vl-stage-wrap label, .vl-stage-wrap span { color: var(--stage-muted) !important; }
.vl-stage-caption { font-size: 13px; color: var(--stage-muted) !important; margin: 6px 0 0 0 !important; line-height: 1.4; }
.vl-stage-caption strong { color: var(--stage-text) !important; }

.vl-stat-strip {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(140px, 1fr));
  border: 1px solid var(--border);
  border-radius: var(--radius);
  background: var(--surface);
  overflow: hidden;
  margin-bottom: 12px;
}
.vl-stat-cell {
  padding: 12px 16px;
  border-right: 1px solid var(--border);
  border-bottom: 1px solid var(--border);
}
.vl-stat-cell span { display: block; font-size: 13px; color: var(--muted) !important; }
.vl-stat-cell strong { display: block; font-size: 20px; font-weight: 600; color: var(--text) !important; margin-top: 2px; font-variant-numeric: tabular-nums; }

.vl-notice {
  border: 1px solid var(--uncertain);
  background: var(--uncertain-tint);
  color: var(--text) !important;
  border-radius: var(--radius);
  padding: 10px 14px;
  font-size: 14px;
  margin-bottom: 12px;
}

.vl-footer {
  margin-top: 32px;
  padding-top: 16px;
  border-top: 1px solid var(--border);
  display: flex;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 8px;
  font-size: 13px;
  color: var(--muted) !important;
}
.vl-footer a { color: var(--accent) !important; text-decoration: none; }
.prose table { width: 100% !important; font-size: 14px !important; border-collapse: collapse !important; }
.prose th, .prose td { border: 1px solid var(--border) !important; padding: 8px 12px !important; color: var(--text) !important; }
.prose th { background: var(--bg) !important; font-weight: 500 !important; color: var(--muted) !important; }
.prose code { font-family: 'IBM Plex Mono', monospace !important; font-size: 13px !important; background: var(--bg) !important; color: var(--text) !important; padding: 1px 5px; border-radius: 4px; }
"""

theme = gr.themes.Base(
    primary_hue="blue",
    neutral_hue="slate",
    radius_size="sm",
    font=[gr.themes.GoogleFont("IBM Plex Sans"), "system-ui", "sans-serif"],
    font_mono=[gr.themes.GoogleFont("IBM Plex Mono"), "ui-monospace", "monospace"],
).set(
    body_background_fill="var(--bg)",
    body_text_color="var(--text)",
    block_background_fill="var(--surface)",
    block_border_color="var(--border)",
    block_label_background_fill="var(--bg)",
    block_label_text_color="var(--muted)",
    block_title_text_color="var(--text)",
    input_background_fill="var(--surface)",
    input_border_color="var(--border)",
    button_secondary_background_fill="var(--surface)",
    button_secondary_text_color="var(--text)",
    button_secondary_border_color="var(--border)",
    table_even_background_fill="var(--surface)",
    table_odd_background_fill="var(--bg)",
    table_border_color="var(--border)",
)

_THEME_TOGGLE_JS = """
() => {
  const root = document.documentElement;
  const cur = root.getAttribute('data-theme');
  const prefersDark = window.matchMedia('(prefers-color-scheme: dark)').matches;
  const resolved = cur === 'dark' || cur === 'light' ? cur : (prefersDark ? 'dark' : 'light');
  const next = resolved === 'dark' ? 'light' : 'dark';
  root.setAttribute('data-theme', next);
  try { localStorage.setItem('vl-theme', next); } catch (e) {}
  return next === 'dark' ? 'Light theme' : 'Dark theme';
}
"""

_blocks_params = inspect.signature(gr.Blocks.__init__).parameters
_launch_params = inspect.signature(gr.Blocks.launch).parameters
_blocks_kwargs = {"title": "VeriLens AI — Deepfake forensics"}
_launch_kwargs = {"server_name": "0.0.0.0", "server_port": int(os.environ.get("PORT", "7860"))}
if "theme" in _blocks_params:
    _blocks_kwargs["theme"] = theme
elif "theme" in _launch_params:
    _launch_kwargs["theme"] = theme
if "css" in _blocks_params:
    _blocks_kwargs["css"] = CUSTOM_CSS
elif "css" in _launch_params:
    _launch_kwargs["css"] = CUSTOM_CSS

with gr.Blocks(**_blocks_kwargs) as demo:
    # Header bar with theme toggle
    with gr.Row(elem_classes=["vl-header-bar"]):
        with gr.Column(scale=5, min_width=220):
            gr.HTML(
                '<div class="vl-brand">'
                '<span class="vl-brand-mark" aria-hidden="true">'
                '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
                '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>'
                '<path d="m9 12 2 2 4-4"/>'
                '</svg>'
                '</span>'
                '<span class="vl-brand-name">VeriLens AI</span>'
                '</div>'
            )
        with gr.Column(scale=2, min_width=180):
            theme_btn = gr.Button("Toggle theme", variant="secondary", size="sm")

    theme_btn.click(fn=None, inputs=None, outputs=[theme_btn], js=_THEME_TOGGLE_JS)

    # Compact hero header
    gr.HTML(
        '<div class="vl-hero-row">'
        '<h1 class="vl-hero-h1">Check if an image, video or voice is fake</h1>'
        f'<p class="vl-hero-sub">Open-weight vision and audio ensembles paired with classical signal checks. {html.escape(ESTIMATE_NOTE)}</p>'
        '</div>'
    )

    with gr.Tabs():
        # ---------------- IMAGE ----------------
        with gr.Tab("Image"):
            with gr.Row():
                with gr.Column(scale=3):
                    img_in = gr.Image(type="filepath", label="Image (JPG, PNG, WEBP, BMP · max 15 MB)")
                    with gr.Accordion("Advanced options", open=False):
                        chk_sal = gr.Checkbox(value=True, label="Generate saliency heatmap")
                        chk_faces = gr.Checkbox(value=True, label="Detect and score isolated face crops")
                    with gr.Row():
                        btn_img = gr.Button("Analyze file", variant="primary", size="lg")
                        btn_sample = gr.Button(
                            "Load sample",
                            variant="secondary",
                            size="lg",
                            visible=SAMPLE_IMAGE_PATH.exists(),
                        )
                with gr.Column(scale=2):
                    img_empty = gr.HTML(
                        _empty_panel_html(
                            "Verdict",
                            "Upload an image and click Analyze file to inspect risk score, model agreement, per-model scores, warnings, and PDF report.",
                        )
                    )
                    with gr.Group(visible=False) as img_result_top:
                        img_panel = gr.HTML()
                        img_pdf = gr.File(label="Download PDF report")

            with gr.Group(visible=False) as img_result_details:
                with gr.Group(elem_classes=["vl-stage-wrap"]):
                    with gr.Tabs():
                        with gr.Tab("Original"):
                            img_orig = gr.Image(show_label=False, interactive=False)
                            gr.HTML('<p class="vl-stage-caption"><strong>Original:</strong> Baseline resized image. Limit: re-encoding or screenshots remove subtle pixels before upload.</p>')
                        with gr.Tab("Faces"):
                            img_faces = gr.Image(show_label=False, interactive=False)
                            gr.HTML('<p class="vl-stage-caption"><strong>Faces:</strong> Detected face crops scored separately for localized edits. Limit: missed or angled faces are not scored individually.</p>')
                        with gr.Tab("Heatmap"):
                            img_hm = gr.Image(show_label=False, interactive=False)
                            gr.HTML('<p class="vl-stage-caption"><strong>Heatmap:</strong> Gradient-times-input sensitivity map. Limit: marks where the model looked, not guaranteed tampering.</p>')
                        with gr.Tab("ELA"):
                            img_ela = gr.Image(show_label=False, interactive=False)
                            gr.HTML('<p class="vl-stage-caption"><strong>ELA:</strong> JPEG re-compression difference map. Limit: repeated social-media saves flatten contrast and create false highlights.</p>')
                        with gr.Tab("FFT"):
                            img_fft = gr.Image(show_label=False, interactive=False)
                            gr.HTML('<p class="vl-stage-caption"><strong>FFT:</strong> 2D Fourier magnitude spectrum checking periodic upsampling. Limit: natural fabrics and moire also form bright peaks.</p>')
                        with gr.Tab("Noise"):
                            img_noise = gr.Image(show_label=False, interactive=False)
                            gr.HTML('<p class="vl-stage-caption"><strong>Noise:</strong> High-pass sensor noise residual. Limit: denoising, smoothing, or portrait blur can mimic synthetic smoothness.</p>')
                with gr.Accordion("Details: metadata, signal checks, and findings", open=False):
                    img_md = gr.Markdown()

            btn_sample.click(_load_sample_image, inputs=None, outputs=[img_in])
            btn_img.click(
                analyze_image_ui,
                inputs=[img_in, chk_sal, chk_faces],
                outputs=[
                    img_empty,
                    img_result_top,
                    img_panel,
                    img_pdf,
                    img_md,
                    img_orig,
                    img_faces,
                    img_hm,
                    img_ela,
                    img_fft,
                    img_noise,
                ],
            ).success(lambda: gr.update(visible=True), outputs=img_result_details)

        # ---------------- VIDEO ----------------
        with gr.Tab("Video"):
            with gr.Row():
                with gr.Column(scale=3):
                    vid_in = gr.Video(label="Video (MP4, WEBM, MOV, AVI, MKV · max 80 MB)")
                    with gr.Accordion("Advanced options", open=False):
                        vid_frames = gr.Slider(4, 24, value=10, step=2, label="Sampled frames")
                        vid_audio = gr.Checkbox(value=True, label="Analyze embedded audio track")
                    btn_vid = gr.Button("Analyze file", variant="primary", size="lg")
                with gr.Column(scale=2):
                    vid_empty = gr.HTML(
                        _empty_panel_html(
                            "Verdict",
                            "Upload a short video to score sampled frames, isolated faces, temporal risk curve, and any embedded audio track.",
                        )
                    )
                    with gr.Group(visible=False) as vid_result_top:
                        vid_panel = gr.HTML()
                        vid_pdf = gr.File(label="Download PDF report")

            with gr.Group(visible=False) as vid_result_details:
                with gr.Group(elem_classes=["vl-stage-wrap"]):
                    vid_timeline = gr.Image(label="Risk score timeline", interactive=False)
                    with gr.Row():
                        vid_ann = gr.Image(label="Peak-risk frame (faces)", interactive=False)
                        vid_hm = gr.Image(label="Peak-risk frame heatmap", interactive=False)
                    with gr.Row():
                        vid_spec = gr.Image(label="Embedded audio spectrogram", interactive=False)
                        vid_gallery = gr.Gallery(label="Sampled keyframes", columns=3, height="auto")
                    gr.HTML('<p class="vl-stage-caption"><strong>Video timeline:</strong> Samples frames across the clip and scores face crops separately. Limit: edits between sampled frames or heavy motion blur can be missed.</p>')
                with gr.Accordion("Details: temporal stats, checks, and findings", open=False):
                    vid_md = gr.Markdown()

            btn_vid.click(
                analyze_video_ui,
                inputs=[vid_in, vid_frames, vid_audio],
                outputs=[
                    vid_empty,
                    vid_result_top,
                    vid_panel,
                    vid_pdf,
                    vid_md,
                    vid_timeline,
                    vid_ann,
                    vid_hm,
                    vid_spec,
                    vid_gallery,
                ],
            ).success(lambda: gr.update(visible=True), outputs=vid_result_details)

        # ---------------- AUDIO ----------------
        with gr.Tab("Audio"):
            with gr.Row():
                with gr.Column(scale=3):
                    aud_in = gr.Audio(type="filepath", label="Audio (WAV, MP3, FLAC, M4A, OGG, AAC, OPUS · max 40 MB)")
                    btn_aud = gr.Button("Analyze file", variant="primary", size="lg")
                with gr.Column(scale=2):
                    aud_empty = gr.HTML(
                        _empty_panel_html(
                            "Verdict",
                            "Upload an audio clip to evaluate 4-second windows at 16 kHz mono across AST-ASVspoof5, XLSR-53, and Wav2Vec2-v2.",
                        )
                    )
                    with gr.Group(visible=False) as aud_result_top:
                        aud_panel = gr.HTML()
                        aud_pdf = gr.File(label="Download PDF report")

            with gr.Group(visible=False) as aud_result_details:
                with gr.Group(elem_classes=["vl-stage-wrap"]):
                    with gr.Row():
                        aud_spec = gr.Image(label="Log-Mel spectrogram (Mel-scale Hz)", interactive=False)
                        aud_wave = gr.Image(label="Waveform with risk windows", interactive=False)
                    gr.HTML('<p class="vl-stage-caption"><strong>Spectrogram and waveform:</strong> Frequency energy and amplitude envelope over time. Limit: low-bitrate codecs, noisy rooms, or background music distort speech cues.</p>')
                with gr.Accordion("Details: acoustic checks and findings", open=False):
                    aud_md = gr.Markdown()

            btn_aud.click(
                analyze_audio_ui,
                inputs=[aud_in],
                outputs=[
                    aud_empty,
                    aud_result_top,
                    aud_panel,
                    aud_pdf,
                    aud_md,
                    aud_spec,
                    aud_wave,
                ],
            ).success(lambda: gr.update(visible=True), outputs=aud_result_details)

        # ---------------- HOW IT WORKS ----------------
        with gr.Tab("How it works"):
            gr.Markdown(
                "### Five-stage pipeline\n"
                "1. **Ingest and validate** — Checks file format, upload size, Pillow verification, and pixel safety cap (25M px). Computes SHA-256 on uploaded bytes.\n"
                "2. **Face and frame extraction** — Detects faces with OpenCV YuNet (Haar fallback on OpenCV 4.x) and decodes video/audio via PyAV.\n"
                "3. **Neural ensemble scoring** — Scores full images/frames, isolated face crops, and overlapping 4-second audio windows at 16 kHz mono.\n"
                "4. **Classical forensic checks** — Computes ELA, 2D FFT spectrum, noise residual statistics, acoustic indicators, EXIF tags, AI software markers, and C2PA header-byte hints.\n"
                f"5. **Estimate and report** — Returns `Likely fake`, `Likely real`, or `Uncertain` with model agreement, warnings, and PDF export. {ESTIMATE_NOTE}\n\n"
                "### When results are unreliable\n"
                "- Heavily re-compressed social-media images, screenshots, low resolution, or dark/blurry frames.\n"
                "- Newer generative models released after the open-weight detectors were trained.\n"
                "- Short audio clips under 2 seconds, noisy environments, music beds, or narrow-band phone audio.\n"
                "- Cases where active models disagree sharply (marked **Uncertain**).\n\n"
                "### Privacy and retention\n"
                "Files processed on this Space are written to temporary storage (`/tmp`) during analysis and automatically cleaned up after 30 minutes. Do not upload confidential or sensitive material to a public Space."
            )

        # ---------------- MODELS ----------------
        with gr.Tab("Models"):
            gr.HTML(
                f'<div class="vl-stat-strip">'
                f'<div class="vl-stat-cell"><span>Total registered</span><strong>{_TOTAL_MODELS}</strong></div>'
                f'<div class="vl-stat-cell"><span>Vision models</span><strong>{_VISION_MODELS}</strong></div>'
                f'<div class="vl-stat-cell"><span>Audio models</span><strong>{_AUDIO_MODELS}</strong></div>'
                f'<div class="vl-stat-cell"><span>Enabled by default</span><strong>{_DEFAULT_MODELS}</strong></div>'
                f'<div class="vl-stat-cell"><span>Non-commercial</span><strong>{_NON_COMM_MODELS}</strong></div>'
                f'</div>'
                + (
                    f'<div class="vl-notice"><strong>License notice:</strong> {_NON_COMM_MODELS} model uses a non-commercial license (CC-BY-NC-3.0). Disable it before commercial deployment.</div>'
                    if _NON_COMM_MODELS > 0
                    else ""
                )
            )
            gr.Dataframe(
                headers=["Model", "Type", "Architecture", "Size", "License", "Status"],
                value=model_rows,
                interactive=False,
            )

        # ---------------- API & DOCS ----------------
        with gr.Tab("API & docs"):
            gr.Markdown(
                "### Call this Space via `gradio_client`\n"
                "ZeroGPU Spaces expose their endpoints through Gradio's queue API so GPU allocation works properly:\n\n"
                "```python\n"
                "from gradio_client import Client, handle_file\n\n"
                'client = Client("shiva-1pandey/verilens-ai")\n'
                'result = client.predict(handle_file("portrait.jpg"), True, True, api_name="/analyze_image_ui")\n'
                "```\n\n"
                "### Full self-hosted SaaS & REST API\n"
                "This public Space runs the Gradio interface on free ZeroGPU hardware. The full repository at "
                "[github.com/Anurag637/Deepfake-Detection](https://github.com/Anurag637/Deepfake-Detection) "
                "includes the React 19 + TypeScript SaaS app (Dashboard, History, Live monitor, API keys, Usage & sandbox plans, Settings) "
                "and FastAPI `/api/v1/*` REST API with Docker support.\n\n"
                "### Responsible use\n"
                f"{ESTIMATE_NOTE} Do not rely on automated scores as standalone legal, journalistic, or disciplinary evidence."
            )

    gr.HTML(
        '<div class="vl-footer">'
        '<span>Temporary Space files auto-delete after 30 min. Verdicts are estimates, never proof.</span>'
        '<span><a href="https://github.com/Anurag637/Deepfake-Detection" target="_blank" rel="noreferrer">GitHub</a> · MIT license</span>'
        '</div>'
    )

    # Hidden JSON endpoints for external custom React frontend (Vercel / HF Static Space)
    with gr.Group(visible=False):
        _api_img_file = gr.File(file_types=["image"])
        _api_sal = gr.Checkbox(value=True)
        _api_faces = gr.Checkbox(value=True)
        _api_vid_file = gr.File(file_types=["video"])
        _api_vid_frames = gr.Number(value=10, precision=0)
        _api_vid_audio = gr.Checkbox(value=True)
        _api_aud_file = gr.File(file_types=["audio"])
        _api_json_out = gr.JSON()
        _api_pdf_out = gr.File()

        _btn_api_health = gr.Button("api_health")
        _btn_api_models = gr.Button("api_models")
        _btn_api_img = gr.Button("api_img")
        _btn_api_vid = gr.Button("api_vid")
        _btn_api_aud = gr.Button("api_aud")

        _btn_api_health.click(api_health, inputs=None, outputs=[_api_json_out], api_name="api_health")
        _btn_api_models.click(api_list_models, inputs=None, outputs=[_api_json_out], api_name="api_list_models")
        _btn_api_img.click(
            api_analyze_image,
            inputs=[_api_img_file, _api_sal, _api_faces],
            outputs=[_api_json_out, _api_pdf_out],
            api_name="api_analyze_image",
        )
        _btn_api_vid.click(
            api_analyze_video,
            inputs=[_api_vid_file, _api_vid_frames, _api_vid_audio],
            outputs=[_api_json_out, _api_pdf_out],
            api_name="api_analyze_video",
        )
        _btn_api_aud.click(
            api_analyze_audio,
            inputs=[_api_aud_file],
            outputs=[_api_json_out, _api_pdf_out],
            api_name="api_analyze_audio",
        )

if __name__ == "__main__":
    demo.queue(max_size=12).launch(**_launch_kwargs)
