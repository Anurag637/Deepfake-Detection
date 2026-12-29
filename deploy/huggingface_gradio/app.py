"""VeriLens AI — Minimal SaaS Gradio Edition (Hugging Face Spaces / Free ZeroGPU).

Design & Security Highlights:
- Cohesive high-contrast minimal Light SaaS palette (explicit !important contrast safety on Gradio 6)
- Zero empty placeholder boxes before scan (results & PDF reveal cleanly after analysis)
- Jargon-free hero; advanced options tucked inside a collapsed accordion
- Strict security: size caps before read_bytes(), MAX_IMAGE_PIXELS bomb guard, Pillow verify(), html.escape()
- Tight ZeroGPU quotas (Image 30s, Audio 25s, Video 60s) + automatic 30-min /tmp cleanup
"""

from __future__ import annotations

import html
import inspect
import os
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
        raise gr.Error(f"{kind.capitalize()} exceeds {max_bytes // (1024 * 1024)} MB safety limit.")
    data = path.read_bytes()
    if kind == "image":
        try:
            with Image.open(path) as im:
                im.verify()
        except Image.DecompressionBombError as exc:
            raise gr.Error("Image dimensions exceed safe processing limits.") from exc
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


def _verdict_palette(verdict: str) -> tuple[str, str, str]:
    if verdict == "Authentic":
        return "#047857", "#ecfdf5", "#a7f3d0"
    if verdict == "Suspicious":
        return "#b45309", "#fffbeb", "#fde68a"
    if verdict == "Inconclusive":
        return "#4338ca", "#eef2ff", "#c7d2fe"
    return "#b91c1c", "#fef2f2", "#fecaca"


def _plain_verdict_label(verdict: str, fake_prob: float) -> str:
    if verdict == "Likely Manipulated":
        return "LIKELY FAKE / AI-GENERATED"
    if verdict == "Authentic":
        return "LIKELY REAL / AUTHENTIC"
    if verdict == "Suspicious":
        return "SUSPICIOUS — LEANING FAKE"
    return "UNCERTAIN — MIXED SIGNALS" if 0.25 <= fake_prob <= 0.75 else "INCONCLUSIVE"


def _render_verdict_card(res) -> str:
    fg, bg, border = _verdict_palette(res.verdict)
    headline = html.escape(_plain_verdict_label(res.verdict, res.fake_probability))
    pct = max(0.0, min(100.0, res.fake_probability * 100.0))
    summary_esc = html.escape(res.summary)

    # Separate Visual vs Audio chips so users immediately see WHICH track triggered
    chips: list[str] = []
    if res.neural_score is not None:
        v_tag = "Fake" if res.neural_score >= 0.55 else ("Suspicious" if res.neural_score >= 0.35 else "Real")
        chips.append(f'<span class="vl-chip">Visual: <strong>{v_tag} ({res.neural_score * 100:.0f}%)</strong></span>')
    if res.face_score is not None:
        f_tag = "Fake" if res.face_score >= 0.55 else ("Suspicious" if res.face_score >= 0.35 else "Real")
        chips.append(f'<span class="vl-chip">Faces: <strong>{f_tag} ({res.face_score * 100:.0f}%)</strong></span>')
    if res.audio_score is not None:
        a_tag = "Fake" if res.audio_score >= 0.55 else ("Suspicious" if res.audio_score >= 0.35 else "Real")
        chips.append(f'<span class="vl-chip">Audio: <strong>{a_tag} ({res.audio_score * 100:.0f}%)</strong></span>')
    chips_html = "".join(chips)

    # Top 3 plain-language reasons
    reasons = [f"<li>{html.escape(f.title)}</li>" for f in res.findings[:3]]
    if res.audio_score is not None and res.audio_score < 0.2 and (res.face_score or res.neural_score or 0) >= 0.55:
        reasons.append(
            "<li>Audio looked clean, but visual cues are strong — newer AI video audio can evade older voice detectors.</li>"
        )
    if res.verdict == "Inconclusive":
        reasons.append(
            f"<li>AI models disagreed ({res.agreement_score * 100:.0f}% agreement). Review individual model scores below.</li>"
        )
    reasons_html = f'<ul class="vl-reasons">{"".join(reasons)}</ul>' if reasons else ""

    # No leading 4-space indentation so nothing can ever be misparsed as a Markdown code block
    return (
        f'<div class="vl-verdict" style="background:{bg};border-color:{border};">'
        f'<div class="vl-verdict-head">'
        f'<span class="vl-verdict-badge" style="color:{fg};border-color:{fg};">{headline}</span>'
        f'<span class="vl-meta">{res.processing_ms} ms</span>'
        f'</div>'
        f'<div class="vl-meter-wrap">'
        f'<div class="vl-meter-labels"><span>0% Real</span><span>AI Risk: <strong>{pct:.1f}%</strong></span><span>100% Fake</span></div>'
        f'<div class="vl-meter-track"><div class="vl-meter-fill" style="width:{max(2.0, pct):.1f}%;background:{fg};"></div></div>'
        f'</div>'
        f'<div class="vl-chips">{chips_html}</div>'
        f'<div class="vl-kpi-grid">'
        f'<div class="vl-kpi"><span>Authenticity</span><strong>{res.authenticity_score:.0f}/100</strong></div>'
        f'<div class="vl-kpi"><span>AI Risk</span><strong>{pct:.1f}%</strong></div>'
        f'<div class="vl-kpi"><span>Confidence</span><strong>{res.confidence * 100:.0f}%</strong></div>'
        f'<div class="vl-kpi"><span>Agreement</span><strong>{res.agreement_score * 100:.0f}%</strong></div>'
        f'</div>'
        f'<p class="vl-verdict-summary">{summary_esc}</p>'
        f'{reasons_html}'
        f'</div>'
    )


def _format_details_md(res) -> str:
    lines: list[str] = []
    all_models = res.model_scores + res.audio_model_scores
    if all_models:
        lines.append("### Model Breakdown")
        lines.append("| Model | Type | AI Risk | Prediction | Time |")
        lines.append("|---|---|---:|---|---:|")
        for m in all_models:
            fp_str = f"{m.fake_probability * 100:.1f}%" if not m.error else "ERR"
            lines.append(
                f"| {m.display_name} | {m.modality.upper()} | {fp_str} | {m.predicted_label} | {m.latency_ms} ms |"
            )
        lines.append("")

    if res.image_forensics and res.image_forensics.indicators:
        lines.append("### Signal Checks")
        lines.append("| Check | Value | Status | Note |")
        lines.append("|---|---:|---|---|")
        for ind in res.image_forensics.indicators:
            val_txt = f"{ind.value} {ind.unit}".strip()
            lines.append(f"| {ind.name} | `{val_txt}` | {ind.status.upper()} | {ind.interpretation} |")
        lines.append("")

    if res.audio_forensics and res.audio_forensics.indicators:
        lines.append("### Acoustic Checks")
        lines.append("| Check | Value | Status | Note |")
        lines.append("|---|---:|---|---|")
        for ind in res.audio_forensics.indicators:
            val_txt = f"{ind.value} {ind.unit}".strip()
            lines.append(f"| {ind.name} | `{val_txt}` | {ind.status.upper()} | {ind.interpretation} |")
        lines.append("")

    if res.findings:
        lines.append("### Key Findings")
        for f in res.findings:
            lines.append(f"- **{f.title}** — {f.detail}")
        lines.append("")

    lines.append(f"`SHA-256: {res.sha256_hash}`")
    return "\n".join(lines)


def _guide_card_html(media_label: str) -> str:
    return f"""
    <div class="vl-guide">
      <div class="vl-guide-title">What you'll get</div>
      <div class="vl-guide-item">
        <span class="vl-step">1</span>
        <div><strong>Clear verdict &amp; score</strong><span>Weighted result across multiple independent AI detectors with agreement score.</span></div>
      </div>
      <div class="vl-guide-item">
        <span class="vl-step">2</span>
        <div><strong>Visual evidence</strong><span>{html.escape(media_label)}</span></div>
      </div>
      <div class="vl-guide-item">
        <span class="vl-step">3</span>
        <div><strong>Downloadable PDF report</strong><span>Includes SHA-256 file fingerprint, scores, and embedded evidence maps.</span></div>
      </div>
    </div>
    """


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

    card = _render_verdict_card(res)
    md = _format_details_md(res)
    annotated = _load_artifact_image(res.id, res.artifacts.get("annotated")) or _load_artifact_image(
        res.id, res.artifacts.get("original")
    )
    heatmap = _load_artifact_image(res.id, res.artifacts.get("heatmap"))
    ela = _load_artifact_image(res.id, res.artifacts.get("ela"))
    fft = _load_artifact_image(res.id, res.artifacts.get("fft"))
    noise = _load_artifact_image(res.id, res.artifacts.get("noise"))
    pdf_path = _save_pdf_temp(res)
    return (
        gr.update(visible=False),
        gr.update(visible=True),
        card,
        pdf_path,
        md,
        annotated,
        heatmap,
        ela,
        fft,
        noise,
    )


@_gpu_decorator(60)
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

    card = _render_verdict_card(res)
    md = _format_details_md(res)
    keyframes = []
    if res.temporal:
        md = (
            f"### Temporal Summary\n"
            f"- Frames sampled: **{res.temporal.frames_sampled}** · Faces detected in: **{res.temporal.faces_detected_frames}** · "
            f"Peak risk: **{res.temporal.max_fake_prob * 100:.1f}%** at `{res.temporal.peak_timestamp_sec:.1f}s` · "
            f"Flicker: `{res.temporal.temporal_flicker_score:.3f}`\n\n"
        ) + md
        for kf in res.temporal.frames:
            if kf.keyframe_artifact:
                im = _load_artifact_image(res.id, kf.keyframe_artifact)
                if im is not None:
                    keyframes.append((im, f"{kf.timestamp_sec:.1f}s · {kf.fake_probability * 100:.0f}% risk"))

    annotated = _load_artifact_image(res.id, res.artifacts.get("annotated")) or _load_artifact_image(
        res.id, res.artifacts.get("original")
    )
    heatmap = _load_artifact_image(res.id, res.artifacts.get("heatmap"))
    spec = _load_artifact_image(res.id, res.artifacts.get("spectrogram"))
    pdf_path = _save_pdf_temp(res)
    return (
        gr.update(visible=False),
        gr.update(visible=True),
        card,
        pdf_path,
        md,
        annotated,
        heatmap,
        spec,
        keyframes,
    )


@_gpu_decorator(25)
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

    card = _render_verdict_card(res)
    md = _format_details_md(res)
    spec = _load_artifact_image(res.id, res.artifacts.get("spectrogram"))
    wave = _load_artifact_image(res.id, res.artifacts.get("waveform"))
    pdf_path = _save_pdf_temp(res)
    return (
        gr.update(visible=False),
        gr.update(visible=True),
        card,
        pdf_path,
        md,
        spec,
        wave,
    )


model_rows = [
    [
        s.display_name,
        s.modality.upper(),
        s.architecture,
        f"{s.size_mb:.1f} MB",
        s.license,
        "Active" if s.default_enabled else "Optional",
    ]
    for s in MODEL_SPECS.values()
]

CUSTOM_CSS = """
.gradio-container {
  max-width: 1120px !important;
  margin: 0 auto !important;
  font-family: 'Inter', ui-sans-serif, system-ui, -apple-system, sans-serif !important;
}
.vl-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 16px;
  flex-wrap: wrap;
  background: #ffffff !important;
  border: 1px solid #e2e8f0 !important;
  border-radius: 14px;
  padding: 20px 24px;
  margin-bottom: 14px;
  box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
}
.vl-brand-row {
  display: flex;
  align-items: center;
  gap: 10px;
  flex-wrap: wrap;
}
.vl-logo-mark {
  width: 34px;
  height: 34px;
  border-radius: 9px;
  background: #0f172a;
  color: #ffffff !important;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  font-weight: 800;
  font-size: 0.9rem;
  letter-spacing: -0.04em;
}
.vl-title {
  margin: 0 !important;
  font-size: 1.45rem !important;
  font-weight: 700 !important;
  color: #0f172a !important;
  letter-spacing: -0.025em;
}
.vl-pill {
  font-size: 0.7rem !important;
  font-weight: 600 !important;
  color: #0369a1 !important;
  background: #e0f2fe !important;
  border: 1px solid #bae6fd !important;
  padding: 2px 9px;
  border-radius: 999px;
}
.vl-subtitle {
  margin: 6px 0 0 0 !important;
  font-size: 0.92rem !important;
  color: #475569 !important;
  line-height: 1.45;
}
.vl-gh-btn {
  display: inline-flex;
  align-items: center;
  padding: 8px 14px;
  border-radius: 9px;
  border: 1px solid #cbd5e1 !important;
  background: #f8fafc !important;
  color: #0f172a !important;
  font-size: 0.82rem;
  font-weight: 600;
  text-decoration: none !important;
  white-space: nowrap;
}
.vl-gh-btn:hover { background: #f1f5f9 !important; }
.vl-guide {
  background: #f8fafc !important;
  border: 1px solid #e2e8f0 !important;
  border-radius: 14px;
  padding: 22px;
  display: flex;
  flex-direction: column;
  gap: 16px;
}
.vl-guide-title {
  font-size: 0.78rem !important;
  font-weight: 700 !important;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: #64748b !important;
}
.vl-guide-item {
  display: flex;
  gap: 12px;
  align-items: flex-start;
}
.vl-step {
  width: 24px;
  height: 24px;
  border-radius: 999px;
  background: #0f172a;
  color: #ffffff !important;
  font-size: 0.75rem;
  font-weight: 700;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
  margin-top: 2px;
}
.vl-guide-item strong {
  display: block;
  font-size: 0.9rem !important;
  color: #0f172a !important;
  margin-bottom: 2px;
}
.vl-guide-item span {
  font-size: 0.82rem !important;
  color: #475569 !important;
  line-height: 1.4;
}
.vl-verdict {
  border: 1px solid #cbd5e1;
  border-radius: 14px;
  padding: 18px 20px;
  margin-bottom: 10px;
}
.vl-verdict-head {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 8px;
}
.vl-verdict-badge {
  font-size: 0.82rem !important;
  font-weight: 700 !important;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  padding: 4px 12px;
  border-radius: 999px;
  border: 1.5px solid currentColor;
  background: #ffffff !important;
}
.vl-meta { font-family: ui-monospace, monospace; font-size: 0.76rem; color: #475569 !important; }
.vl-kpi-grid {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 8px;
  margin: 14px 0 12px 0;
}
@media (max-width: 640px) {
  .vl-kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
.vl-kpi {
  background: #ffffff !important;
  border: 1px solid #e2e8f0 !important;
  border-radius: 10px;
  padding: 9px 10px;
  text-align: center;
}
.vl-kpi span {
  display: block;
  font-size: 0.68rem !important;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  color: #64748b !important;
}
.vl-kpi strong {
  font-size: 1.02rem !important;
  font-family: ui-monospace, monospace;
  color: #0f172a !important;
}
.vl-meter-wrap { margin: 14px 0 10px 0; }
.vl-meter-labels {
  display: flex;
  justify-content: space-between;
  font-size: 0.72rem !important;
  color: #475569 !important;
  margin-bottom: 5px;
}
.vl-meter-labels strong { color: #0f172a !important; font-family: ui-monospace, monospace; }
.vl-meter-track {
  width: 100%;
  height: 10px;
  background: #ffffff !important;
  border: 1px solid #cbd5e1;
  border-radius: 999px;
  overflow: hidden;
}
.vl-meter-fill { height: 100%; border-radius: 999px; }
.vl-chips { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 10px; }
.vl-chip {
  font-size: 0.75rem !important;
  color: #334155 !important;
  background: #ffffff !important;
  border: 1px solid #cbd5e1 !important;
  border-radius: 8px;
  padding: 3px 9px;
}
.vl-chip strong { color: #0f172a !important; }
.vl-reasons {
  margin: 10px 0 0 0 !important;
  padding-left: 18px !important;
  font-size: 0.81rem !important;
  color: #1e293b !important;
  line-height: 1.45;
}
.vl-reasons li { margin-bottom: 3px; }
.vl-verdict-summary {
  margin: 0 !important;
  font-size: 0.86rem !important;
  color: #1e293b !important;
  line-height: 1.45;
}
.vl-note {
  margin-top: 10px;
  padding: 9px 12px;
  border-radius: 8px;
  background: #ffffff !important;
  border-left: 3px solid #4338ca;
  font-size: 0.8rem !important;
  color: #334155 !important;
  line-height: 1.4;
}
.vl-footer-note {
  margin-top: 14px;
  padding-top: 10px;
  border-top: 1px solid #e2e8f0;
  font-size: 0.76rem !important;
  color: #64748b !important;
  display: flex;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 8px;
}
"""

theme = gr.themes.Default(
    primary_hue="slate",
    secondary_hue="sky",
    neutral_hue="slate",
    radius_size="md",
)

_blocks_params = inspect.signature(gr.Blocks.__init__).parameters
_launch_params = inspect.signature(gr.Blocks.launch).parameters
_blocks_kwargs = {"title": "VeriLens AI — Deepfake Detection"}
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
    gr.HTML(
        """
        <header class="vl-header">
          <div>
            <div class="vl-brand-row">
              <span class="vl-logo-mark" aria-hidden="true">VL</span>
              <h1 class="vl-title">VeriLens AI</h1>
              <span class="vl-pill">Deepfake Detection</span>
            </div>
            <p class="vl-subtitle">Check whether an image, video, or voice clip is authentic or AI-generated.</p>
          </div>
          <a class="vl-gh-btn" href="https://github.com/Anurag637/Deepfake-Detection" target="_blank" rel="noreferrer">
            GitHub Source &amp; Full SaaS →
          </a>
        </header>
        """
    )

    with gr.Tabs():
        # ---------------- IMAGE ----------------
        with gr.Tab("Image"):
            with gr.Row():
                with gr.Column(scale=1):
                    img_in = gr.Image(type="filepath", label="Upload image (JPG, PNG, WEBP · max 15 MB)")
                    with gr.Accordion("Advanced options", open=False):
                        chk_sal = gr.Checkbox(value=True, label="Highlight suspicious regions (saliency)")
                        chk_faces = gr.Checkbox(value=True, label="Analyze detected faces separately")
                    btn_img = gr.Button("Analyze image", variant="primary", size="lg")
                with gr.Column(scale=1):
                    img_guide = gr.HTML(
                        _guide_card_html("Face boxes, attention heatmap, compression (ELA), frequency (FFT) & noise maps.")
                    )
                    with gr.Group(visible=False) as img_result_top:
                        img_card = gr.HTML()
                        img_pdf = gr.File(label="Download PDF report")

            with gr.Group(visible=False) as img_result_details:
                gr.Markdown("---")
                with gr.Row():
                    img_ann = gr.Image(label="Faces & framing", interactive=False)
                    img_hm = gr.Image(label="Suspicious regions heatmap", interactive=False)
                with gr.Row():
                    img_ela = gr.Image(label="Compression map (ELA)", interactive=False)
                    img_fft = gr.Image(label="Frequency spectrum (FFT)", interactive=False)
                with gr.Row():
                    img_noise = gr.Image(label="Noise residual map", interactive=False)
                img_md = gr.Markdown()

            btn_img.click(
                analyze_image_ui,
                inputs=[img_in, chk_sal, chk_faces],
                outputs=[
                    img_guide,
                    img_result_top,
                    img_card,
                    img_pdf,
                    img_md,
                    img_ann,
                    img_hm,
                    img_ela,
                    img_fft,
                    img_noise,
                ],
            ).success(lambda: gr.update(visible=True), outputs=img_result_details)

        # ---------------- VIDEO ----------------
        with gr.Tab("Video"):
            with gr.Row():
                with gr.Column(scale=1):
                    vid_in = gr.Video(label="Upload short video (MP4, WEBM, MOV · max 80 MB)")
                    with gr.Accordion("Advanced options", open=False):
                        vid_frames = gr.Slider(4, 24, value=10, step=2, label="Frames to sample")
                        vid_audio = gr.Checkbox(value=True, label="Also check audio track for voice cloning")
                    btn_vid = gr.Button("Analyze video", variant="primary", size="lg")
                with gr.Column(scale=1):
                    vid_guide = gr.HTML(
                        _guide_card_html("Peak-risk keyframe, timeline gallery, saliency overlay & embedded audio spectrogram.")
                    )
                    with gr.Group(visible=False) as vid_result_top:
                        vid_card = gr.HTML()
                        vid_pdf = gr.File(label="Download PDF report")

            with gr.Group(visible=False) as vid_result_details:
                gr.Markdown("---")
                with gr.Row():
                    vid_ann = gr.Image(label="Peak-risk frame", interactive=False)
                    vid_hm = gr.Image(label="Frame heatmap", interactive=False)
                with gr.Row():
                    vid_spec = gr.Image(label="Audio spectrogram", interactive=False)
                    vid_gallery = gr.Gallery(label="Sampled timeline frames", columns=3, height="auto")
                vid_md = gr.Markdown()

            btn_vid.click(
                analyze_video_ui,
                inputs=[vid_in, vid_frames, vid_audio],
                outputs=[
                    vid_guide,
                    vid_result_top,
                    vid_card,
                    vid_pdf,
                    vid_md,
                    vid_ann,
                    vid_hm,
                    vid_spec,
                    vid_gallery,
                ],
            ).success(lambda: gr.update(visible=True), outputs=vid_result_details)

        # ---------------- AUDIO ----------------
        with gr.Tab("Audio"):
            with gr.Row():
                with gr.Column(scale=1):
                    aud_in = gr.Audio(type="filepath", label="Upload audio (WAV, MP3, FLAC, M4A, OGG · max 40 MB)")
                    btn_aud = gr.Button("Analyze audio", variant="primary", size="lg")
                with gr.Column(scale=1):
                    aud_guide = gr.HTML(
                        _guide_card_html("Log-Mel frequency spectrogram, shaded risk waveform & acoustic indicator table.")
                    )
                    with gr.Group(visible=False) as aud_result_top:
                        aud_card = gr.HTML()
                        aud_pdf = gr.File(label="Download PDF report")

            with gr.Group(visible=False) as aud_result_details:
                gr.Markdown("---")
                with gr.Row():
                    aud_spec = gr.Image(label="Log-Mel spectrogram", interactive=False)
                    aud_wave = gr.Image(label="Waveform risk regions", interactive=False)
                aud_md = gr.Markdown()

            btn_aud.click(
                analyze_audio_ui,
                inputs=[aud_in],
                outputs=[
                    aud_guide,
                    aud_result_top,
                    aud_card,
                    aud_pdf,
                    aud_md,
                    aud_spec,
                    aud_wave,
                ],
            ).success(lambda: gr.update(visible=True), outputs=aud_result_details)

        # ---------------- MODELS & INFO ----------------
        with gr.Tab("Models & Info"):
            gr.Markdown(
                "### Open-Weight Models Used\n"
                "VeriLens AI combines multiple open-source neural detectors rather than relying on a single model. "
                "Sign in to Hugging Face for a higher free daily ZeroGPU quota."
            )
            gr.Dataframe(
                headers=["Model", "Modality", "Architecture", "Weights", "License", "Status"],
                value=model_rows,
                interactive=False,
            )
            gr.Markdown(
                "### Full SaaS Platform\n"
                "The repository includes a full **React 19 + FastAPI SaaS platform** with accounts, API keys (`vl_live_*`), "
                "rate limiting, security headers, analytics dashboard, live webcam monitor, Docker setup, and PyTorch `timm` training scripts: "
                "[**github.com/Anurag637/Deepfake-Detection**](https://github.com/Anurag637/Deepfake-Detection)\n\n"
                "### Responsible Use\n"
                "Predictions are **probabilistic estimates**, not standalone legal or journalistic proof. Heavy compression, low lighting, "
                "or unseen generative models may cause detectors to disagree."
            )

    gr.HTML(
        """
        <div class="vl-footer-note">
          <span>Temporary files auto-delete after 30 min — do not upload confidential personal media.</span>
          <span>Built by Anurag Pandey (@Anurag637) · MIT License</span>
        </div>
        """
    )

if __name__ == "__main__":
    demo.queue(max_size=12).launch(**_launch_kwargs)
