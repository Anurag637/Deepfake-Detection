"""VeriLens AI v2.0 — Enterprise Dark-Obsidian Forensics Studio (Hugging Face Spaces / ZeroGPU).

Features:
- Cohesive dark-obsidian company-level theme overriding default Gradio chrome & footer
- Inline SVG VeriLens shield brand mark, trust ribbon, zero empty boxes before scan
- Executive SVG semicircle authenticity gauge + unambiguous REAL/FAKE banner + risk bar
- Separate Visual / Faces / Audio chips + Top-3 plain-language bullet reasons
- Dual-model audio spoof ensemble (Wav2Vec2-v2 + Wav2Vec2-v1) & dominant-risk fusion
- Video dark-obsidian Temporal Risk Timeline Chart PNG + sampled keyframe gallery
- 5 Image forensic maps (Faces, Saliency, ELA, 2D FFT, Noise Residual) + corner watermark hint
- Security: MAX_IMAGE_PIXELS bomb cap, pre-read size limits, Pillow verify(), html.escape(), 30-min /tmp cleanup
"""

from __future__ import annotations

import html
import inspect
import math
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


def _verdict_palette(verdict: str) -> tuple[str, str, str]:
    if verdict == "Authentic":
        return "#34d399", "rgba(16,185,129,0.12)", "rgba(52,211,153,0.45)"
    if verdict == "Suspicious":
        return "#fbbf24", "rgba(245,158,11,0.12)", "rgba(251,191,36,0.45)"
    if verdict == "Inconclusive":
        return "#a5b4fc", "rgba(99,102,241,0.14)", "rgba(165,180,252,0.45)"
    return "#f87171", "rgba(239,68,68,0.13)", "rgba(248,113,113,0.50)"


def _plain_verdict_label(verdict: str) -> str:
    if verdict == "Likely Manipulated":
        return "LIKELY FAKE / AI-GENERATED"
    if verdict == "Authentic":
        return "LIKELY REAL / AUTHENTIC"
    if verdict == "Suspicious":
        return "SUSPICIOUS — LEANING FAKE"
    return "UNCERTAIN — MIXED SIGNALS"


def _render_verdict_card(res) -> str:
    fg, bg, border = _verdict_palette(res.verdict)
    headline = html.escape(_plain_verdict_label(res.verdict))
    fake_pct = max(0.0, min(100.0, res.fake_probability * 100.0))
    auth = max(0.0, min(100.0, res.authenticity_score))
    summary_esc = html.escape(res.summary)

    # Semicircle SVG authenticity gauge (r=54 -> arc length pi*54)
    r = 54
    circ = math.pi * r
    dash_off = circ * (1.0 - auth / 100.0)

    chips: list[str] = []
    if res.neural_score is not None:
        tag = "Fake" if res.neural_score >= 0.55 else ("Suspicious" if res.neural_score >= 0.35 else "Real")
        c = "#f87171" if res.neural_score >= 0.55 else ("#fbbf24" if res.neural_score >= 0.35 else "#34d399")
        chips.append(f'<span class="vl-chip">Visual <strong style="color:{c}!important;">{tag} {res.neural_score * 100:.0f}%</strong></span>')
    if res.face_score is not None:
        tag = "Fake" if res.face_score >= 0.55 else ("Suspicious" if res.face_score >= 0.35 else "Real")
        c = "#f87171" if res.face_score >= 0.55 else ("#fbbf24" if res.face_score >= 0.35 else "#34d399")
        chips.append(f'<span class="vl-chip">Faces <strong style="color:{c}!important;">{tag} {res.face_score * 100:.0f}%</strong></span>')
    if res.audio_score is not None:
        tag = "Fake" if res.audio_score >= 0.55 else ("Suspicious" if res.audio_score >= 0.35 else "Real")
        c = "#f87171" if res.audio_score >= 0.55 else ("#fbbf24" if res.audio_score >= 0.35 else "#34d399")
        chips.append(f'<span class="vl-chip">Audio <strong style="color:{c}!important;">{tag} {res.audio_score * 100:.0f}%</strong></span>')
    # Also show per-model score pills on audio-only scans so users see exact ensemble votes
    if not res.model_scores and res.audio_model_scores:
        for ms in res.audio_model_scores:
            if ms.error:
                continue
            m_tag = "Fake" if ms.fake_probability >= 0.55 else ("Suspicious" if ms.fake_probability >= 0.35 else "Real")
            mc = "#f87171" if ms.fake_probability >= 0.55 else ("#fbbf24" if ms.fake_probability >= 0.35 else "#34d399")
            chips.append(
                f'<span class="vl-chip">{html.escape(ms.short_name)} '
                f'<strong style="color:{mc}!important;">{m_tag} {ms.fake_probability * 100:.0f}%</strong></span>'
            )
    chips_html = "".join(chips)

    reasons = [f"<li>{html.escape(f.title)}</li>" for f in res.findings[:3]]
    if res.audio_score is not None and res.audio_score < 0.2 and (res.face_score or res.neural_score or 0) >= 0.55:
        reasons.append(
            "<li>Audio track alone looked clean, but strong visual signals indicate AI generation.</li>"
        )
    if res.verdict == "Inconclusive":
        reasons.append(
            f"<li>Models disagreed ({res.agreement_score * 100:.0f}% agreement). Inspect individual scores in Technical breakdown.</li>"
        )
    reasons_html = f'<ul class="vl-reasons">{"".join(reasons)}</ul>' if reasons else ""

    # Strictly unindented single-line concatenation so Gradio/Markdown never treats HTML as code
    return (
        f'<div class="vl-verdict" style="background:{bg}!important;border-color:{border}!important;">'
        f'<div class="vl-verdict-top">'
        f'<div class="vl-gauge-box">'
        f'<svg viewBox="0 0 132 76" width="132" height="76" role="img" aria-label="Authenticity {auth:.0f} out of 100">'
        f'<path d="M 12 66 A 54 54 0 0 1 120 66" fill="none" stroke="rgba(148,163,184,0.22)" stroke-width="11" stroke-linecap="round"/>'
        f'<path d="M 12 66 A 54 54 0 0 1 120 66" fill="none" stroke="{fg}" stroke-width="11" stroke-linecap="round" '
        f'stroke-dasharray="{circ:.2f}" stroke-dashoffset="{dash_off:.2f}"/>'
        f'<text x="66" y="54" text-anchor="middle" fill="#f8fafc" font-size="22" font-weight="800" font-family="ui-monospace,monospace">{auth:.0f}</text>'
        f'<text x="66" y="69" text-anchor="middle" fill="#94a3b8" font-size="8.5" font-weight="600" letter-spacing="0.08em">AUTHENTICITY</text>'
        f'</svg>'
        f'</div>'
        f'<div class="vl-verdict-main">'
        f'<div class="vl-verdict-head">'
        f'<span class="vl-verdict-pill" style="color:{fg}!important;border-color:{fg}!important;">{headline}</span>'
        f'<span class="vl-latency">{res.processing_ms} ms</span>'
        f'</div>'
        f'<div class="vl-meter-labels"><span>0% Real</span><span>AI Risk <strong>{fake_pct:.1f}%</strong></span><span>100% Fake</span></div>'
        f'<div class="vl-meter-track"><div class="vl-meter-fill" style="width:{max(2.0, fake_pct):.1f}%;background:{fg};"></div></div>'
        f'<div class="vl-chips">{chips_html}</div>'
        f'</div>'
        f'</div>'
        f'<div class="vl-kpi-row">'
        f'<div class="vl-kpi"><span>AI Risk</span><strong>{fake_pct:.1f}%</strong></div>'
        f'<div class="vl-kpi"><span>Confidence</span><strong>{res.confidence * 100:.0f}%</strong></div>'
        f'<div class="vl-kpi"><span>Agreement</span><strong>{res.agreement_score * 100:.0f}%</strong></div>'
        f'<div class="vl-kpi"><span>Risk Level</span><strong>{html.escape(res.risk_level.upper())}</strong></div>'
        f'</div>'
        f'<p class="vl-verdict-summary">{summary_esc}</p>'
        f'{reasons_html}'
        f'</div>'
    )


def _format_details_md(res) -> str:
    lines: list[str] = []
    all_models = res.model_scores + res.audio_model_scores
    if all_models:
        lines.append("### Neural Ensemble Scores")
        lines.append("| Model | Track | AI Risk | Prediction | Latency |")
        lines.append("|---|---|---:|---|---:|")
        for m in all_models:
            fp_str = f"{m.fake_probability * 100:.1f}%" if not m.error else "ERR"
            lines.append(
                f"| {m.display_name} | {m.modality.upper()} | {fp_str} | {m.predicted_label} | {m.latency_ms} ms |"
            )
        lines.append("")

    if res.image_forensics and res.image_forensics.indicators:
        lines.append("### Classical Signal & Provenance Checks")
        lines.append("| Check | Value | Status | Interpretation |")
        lines.append("|---|---:|---|---|")
        for ind in res.image_forensics.indicators:
            val_txt = f"{ind.value} {ind.unit}".strip()
            lines.append(f"| {ind.name} | `{val_txt}` | {ind.status.upper()} | {ind.interpretation} |")
        lines.append("")

    if res.audio_forensics and res.audio_forensics.indicators:
        lines.append("### Acoustic Forensics Checks")
        lines.append("| Check | Value | Status | Interpretation |")
        lines.append("|---|---:|---|---|")
        for ind in res.audio_forensics.indicators:
            val_txt = f"{ind.value} {ind.unit}".strip()
            lines.append(f"| {ind.name} | `{val_txt}` | {ind.status.upper()} | {ind.interpretation} |")
        lines.append("")

    if res.findings:
        lines.append("### Forensic Findings")
        for f in res.findings:
            lines.append(f"- **[{f.severity.upper()}] {f.title}** — {f.detail}")
        lines.append("")

    lines.append(f"`SHA-256: {res.sha256_hash}`")
    return "\n".join(lines)


def _guide_card_html(title: str, evidence_desc: str) -> str:
    return (
        f'<div class="vl-guide">'
        f'<div class="vl-guide-eyebrow">{html.escape(title)}</div>'
        f'<div class="vl-guide-step"><span class="vl-step-num">01</span><div><strong>Verdict &amp; Risk Gauge</strong><span>Clear Likely Fake, Likely Real, or Uncertain call with separate Visual, Face, and Audio risk scores.</span></div></div>'
        f'<div class="vl-guide-step"><span class="vl-step-num">02</span><div><strong>Forensic Visual Evidence</strong><span>{html.escape(evidence_desc)}</span></div></div>'
        f'<div class="vl-guide-step"><span class="vl-step-num">03</span><div><strong>Audit-Ready PDF Report</strong><span>Export embedded evidence maps, model scores, and SHA-256 file integrity fingerprint.</span></div></div>'
        f'<div class="vl-guide-foot">Runs on dedicated ZeroGPU inference · Temporary files auto-cleared in 30 min</div>'
        f'</div>'
    )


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

    card = _render_verdict_card(res)
    md = _format_details_md(res)
    keyframes = []
    if res.temporal:
        md = (
            f"### Temporal Video Summary\n"
            f"- Frames sampled: **{res.temporal.frames_sampled}** · Faces detected in: **{res.temporal.faces_detected_frames}** · "
            f"Mean: **{res.temporal.mean_fake_prob * 100:.1f}%** · P90: **{res.temporal.p90_fake_prob * 100:.1f}%** · "
            f"Peak: **{res.temporal.max_fake_prob * 100:.1f}%** at `{res.temporal.peak_timestamp_sec:.1f}s` · "
            f"Flicker: `{res.temporal.temporal_flicker_score:.3f}`\n\n"
        ) + md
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
        card,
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
        "Default" if s.default_enabled else "Optional",
    ]
    for s in MODEL_SPECS.values()
]

CUSTOM_CSS = """
:root {
  --vl-bg: #05080f;
  --vl-surface: #0b1120;
  --vl-surface-2: #111a2e;
  --vl-border: #1e2c45;
  --vl-border-strong: #314669;
  --vl-text: #f8fafc;
  --vl-text-2: #cbd5e1;
  --vl-muted: #94a3b8;
  --vl-accent: #38bdf8;
}
html, body, .gradio-container {
  background:
    radial-gradient(ellipse 80% 42% at 50% -8%, rgba(56,189,248,0.14), transparent 65%),
    var(--vl-bg) !important;
  color: var(--vl-text) !important;
  font-family: 'Inter', ui-sans-serif, system-ui, -apple-system, sans-serif !important;
}
.gradio-container {
  max-width: 1180px !important;
  margin: 0 auto !important;
  padding: 20px 20px 32px 20px !important;
}
footer { display: none !important; }

/* Override Gradio panels/blocks into sleek enterprise obsidian surfaces */
.gr-box, .gr-panel, .gr-form, .block, .form {
  background: var(--vl-surface) !important;
  border-color: var(--vl-border) !important;
  color: var(--vl-text) !important;
}
.tab-nav, [role="tablist"] {
  border-bottom: 1px solid var(--vl-border) !important;
  gap: 6px !important;
  margin-bottom: 16px !important;
}
[role="tablist"] button {
  background: transparent !important;
  color: var(--vl-muted) !important;
  border: 1px solid transparent !important;
  border-radius: 8px 8px 0 0 !important;
  padding: 10px 18px !important;
  font-weight: 600 !important;
  font-size: 0.88rem !important;
}
[role="tablist"] button:hover { color: var(--vl-text) !important; }
[role="tablist"] button[aria-selected="true"],
[role="tablist"] button.selected {
  color: var(--vl-accent) !important;
  border-bottom: 2px solid var(--vl-accent) !important;
  background: rgba(56,189,248,0.08) !important;
}
button.primary, button.lg.primary {
  background: linear-gradient(135deg, #0ea5e9 0%, #38bdf8 100%) !important;
  color: #04101b !important;
  border: 1px solid rgba(125,211,252,0.5) !important;
  font-weight: 700 !important;
  border-radius: 10px !important;
  letter-spacing: -0.01em !important;
  box-shadow: 0 8px 24px -10px rgba(56,189,248,0.65) !important;
}
button.primary:hover { filter: brightness(1.08) !important; }
label, .label-wrap, span[data-testid="block-info"], .prose, .markdown-body {
  color: var(--vl-text-2) !important;
}
.prose h1, .prose h2, .prose h3, .prose strong { color: var(--vl-text) !important; }
.prose table { border-color: var(--vl-border) !important; width: 100% !important; }
.prose th { background: var(--vl-surface-2) !important; color: var(--vl-text) !important; border-color: var(--vl-border) !important; }
.prose td { color: var(--vl-text-2) !important; border-color: var(--vl-border) !important; }
.prose code { background: var(--vl-surface-2) !important; color: #7dd3fc !important; padding: 1px 5px; border-radius: 4px; }

/* Custom Enterprise Header */
.vl-nav {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 16px;
  flex-wrap: wrap;
  background: rgba(11,17,32,0.88) !important;
  border: 1px solid var(--vl-border) !important;
  border-radius: 14px;
  padding: 16px 22px;
  margin-bottom: 14px;
  box-shadow: 0 1px 0 rgba(255,255,255,0.05) inset, 0 20px 44px -26px rgba(0,0,0,0.9);
}
.vl-brand { display: flex; align-items: center; gap: 12px; }
.vl-brand h1 {
  margin: 0 !important;
  font-size: 1.38rem !important;
  font-weight: 700 !important;
  color: #f8fafc !important;
  letter-spacing: -0.025em;
  line-height: 1.1;
}
.vl-brand-sub {
  margin: 3px 0 0 0 !important;
  font-size: 0.84rem !important;
  color: #94a3b8 !important;
}
.vl-nav-right { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
.vl-live-pill {
  display: inline-flex; align-items: center; gap: 6px;
  font-size: 0.72rem !important; font-weight: 600 !important;
  color: #34d399 !important; background: rgba(16,185,129,0.12) !important;
  border: 1px solid rgba(52,211,153,0.35) !important;
  padding: 5px 11px; border-radius: 999px;
}
.vl-dot {
  width: 7px; height: 7px; border-radius: 999px; background: #34d399;
  box-shadow: 0 0 8px #34d399;
}
.vl-nav-cta {
  display: inline-flex; align-items: center;
  padding: 7px 14px; border-radius: 9px;
  border: 1px solid var(--vl-border-strong) !important;
  background: var(--vl-surface-2) !important;
  color: #f8fafc !important;
  font-size: 0.8rem !important; font-weight: 600 !important;
  text-decoration: none !important;
}
.vl-nav-cta:hover { border-color: var(--vl-accent) !important; color: var(--vl-accent) !important; }

/* Metrics Ribbon */
.vl-ribbon {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 10px;
  margin-bottom: 18px;
}
@media (max-width: 720px) { .vl-ribbon { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
.vl-rib-item {
  background: var(--vl-surface) !important;
  border: 1px solid var(--vl-border) !important;
  border-radius: 10px;
  padding: 10px 14px;
}
.vl-rib-item strong { display: block; font-size: 0.86rem !important; color: #f8fafc !important; }
.vl-rib-item span { font-size: 0.72rem !important; color: #94a3b8 !important; }

/* Empty-State Guide Card */
.vl-guide {
  background: linear-gradient(180deg, rgba(17,26,46,0.92), rgba(11,17,32,0.96)) !important;
  border: 1px solid var(--vl-border) !important;
  border-radius: 14px;
  padding: 22px;
  display: flex;
  flex-direction: column;
  gap: 16px;
}
.vl-guide-eyebrow {
  font-size: 0.7rem !important; font-weight: 700 !important;
  text-transform: uppercase; letter-spacing: 0.09em; color: #38bdf8 !important;
}
.vl-guide-step { display: flex; gap: 13px; align-items: flex-start; }
.vl-step-num {
  font-family: ui-monospace, monospace;
  font-size: 0.74rem !important; font-weight: 700 !important;
  color: #38bdf8 !important; background: rgba(56,189,248,0.12) !important;
  border: 1px solid rgba(56,189,248,0.3) !important;
  border-radius: 8px; padding: 4px 8px; flex-shrink: 0;
}
.vl-guide-step strong { display: block; font-size: 0.9rem !important; color: #f8fafc !important; margin-bottom: 2px; }
.vl-guide-step span { font-size: 0.8rem !important; color: #94a3b8 !important; line-height: 1.45; }
.vl-guide-foot {
  border-top: 1px solid var(--vl-border); padding-top: 11px;
  font-size: 0.74rem !important; color: #64748b !important;
}

/* Executive Verdict Card */
.vl-verdict {
  border: 1px solid var(--vl-border);
  border-radius: 14px;
  padding: 18px;
  margin-bottom: 10px;
}
.vl-verdict-top {
  display: flex;
  gap: 16px;
  align-items: center;
  flex-wrap: wrap;
}
.vl-gauge-box {
  background: rgba(5,8,15,0.55) !important;
  border: 1px solid rgba(148,163,184,0.18);
  border-radius: 12px;
  padding: 6px 10px;
  flex-shrink: 0;
}
.vl-verdict-main { flex: 1; min-width: 210px; }
.vl-verdict-head {
  display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap;
  margin-bottom: 10px;
}
.vl-verdict-pill {
  font-size: 0.78rem !important; font-weight: 800 !important;
  letter-spacing: 0.05em; padding: 4px 11px; border-radius: 999px;
  border: 1.5px solid currentColor; background: rgba(5,8,15,0.65) !important;
}
.vl-latency { font-family: ui-monospace, monospace; font-size: 0.74rem !important; color: #94a3b8 !important; }
.vl-meter-labels {
  display: flex; justify-content: space-between;
  font-size: 0.7rem !important; color: #94a3b8 !important; margin-bottom: 5px;
}
.vl-meter-labels strong { color: #f8fafc !important; font-family: ui-monospace, monospace; }
.vl-meter-track {
  width: 100%; height: 9px; background: rgba(5,8,15,0.7) !important;
  border: 1px solid rgba(148,163,184,0.2); border-radius: 999px; overflow: hidden;
}
.vl-meter-fill { height: 100%; border-radius: 999px; }
.vl-chips { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 10px; }
.vl-chip {
  font-size: 0.73rem !important; color: #cbd5e1 !important;
  background: rgba(5,8,15,0.6) !important;
  border: 1px solid rgba(148,163,184,0.22);
  border-radius: 7px; padding: 3px 9px;
}
.vl-kpi-row {
  display: grid; grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 8px; margin: 14px 0 10px 0;
}
@media (max-width: 640px) { .vl-kpi-row { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
.vl-kpi {
  background: rgba(5,8,15,0.5) !important;
  border: 1px solid rgba(148,163,184,0.16);
  border-radius: 9px; padding: 8px 10px; text-align: center;
}
.vl-kpi span { display: block; font-size: 0.66rem !important; text-transform: uppercase; letter-spacing: 0.05em; color: #94a3b8 !important; }
.vl-kpi strong { font-size: 0.98rem !important; font-family: ui-monospace, monospace; color: #f8fafc !important; }
.vl-verdict-summary { margin: 0 !important; font-size: 0.84rem !important; color: #e2e8f0 !important; line-height: 1.45; }
.vl-reasons { margin: 9px 0 0 0 !important; padding-left: 18px !important; font-size: 0.8rem !important; color: #cbd5e1 !important; line-height: 1.45; }
.vl-reasons li { margin-bottom: 3px; }

.vl-section-label {
  font-size: 0.72rem !important; font-weight: 700 !important;
  text-transform: uppercase; letter-spacing: 0.08em; color: #38bdf8 !important;
  margin: 14px 0 8px 0;
}
.vl-footer {
  margin-top: 24px;
  padding: 14px 4px 0 4px;
  border-top: 1px solid var(--vl-border);
  display: flex;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 10px;
  font-size: 0.76rem !important;
  color: #64748b !important;
}
.vl-footer a { color: #38bdf8 !important; text-decoration: none; }
"""

theme = gr.themes.Base(
    primary_hue="sky",
    neutral_hue="slate",
    radius_size="md",
    font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui"],
    font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "ui-monospace", "monospace"],
).set(
    body_background_fill="#05080f",
    body_text_color="#f8fafc",
    block_background_fill="#0b1120",
    block_border_color="#1e2c45",
    block_label_background_fill="#111a2e",
    block_label_text_color="#cbd5e1",
    block_title_text_color="#f8fafc",
    input_background_fill="#111a2e",
    input_border_color="#1e2c45",
    button_secondary_background_fill="#111a2e",
    button_secondary_text_color="#f1f5f9",
    button_secondary_border_color="#314669",
    table_even_background_fill="#0b1120",
    table_odd_background_fill="#0f172a",
    table_border_color="#1e2c45",
)

_blocks_params = inspect.signature(gr.Blocks.__init__).parameters
_launch_params = inspect.signature(gr.Blocks.launch).parameters
_blocks_kwargs = {"title": "VeriLens AI — Deepfake Forensics Studio"}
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
        '<div class="vl-nav">'
        '<div class="vl-brand">'
        '<svg width="38" height="38" viewBox="0 0 38 38" aria-hidden="true">'
        '<rect width="38" height="38" rx="10" fill="rgba(56,189,248,0.14)" stroke="#38bdf8" stroke-width="1.2"/>'
        '<path d="M19 8.5L28 12.2V18.8C28 24.4 24.1 29.1 19 30.8C13.9 29.1 10 24.4 10 18.8V12.2L19 8.5Z" fill="none" stroke="#38bdf8" stroke-width="2" stroke-linejoin="round"/>'
        '<path d="M15.2 19.2L17.9 21.9L23.2 16.4" fill="none" stroke="#f8fafc" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"/>'
        '</svg>'
        '<div><h1>VeriLens AI</h1><p class="vl-brand-sub">Multimodal deepfake verification for images, video, and voice</p></div>'
        '</div>'
        '<div class="vl-nav-right">'
        '<span class="vl-live-pill"><span class="vl-dot"></span>ZeroGPU Live</span>'
        '<a class="vl-nav-cta" href="https://github.com/Anurag637/Deepfake-Detection" target="_blank" rel="noreferrer">Full SaaS &amp; API on GitHub →</a>'
        '</div>'
        '</div>'
        '<div class="vl-ribbon">'
        '<div class="vl-rib-item"><strong>7 Open-Weight Detectors</strong><span>4 Vision + 3 Audio Ensemble</span></div>'
        '<div class="vl-rib-item"><strong>Visual Proof Maps</strong><span>Saliency · ELA · FFT · Noise</span></div>'
        '<div class="vl-rib-item"><strong>Temporal Video Check</strong><span>Face Tracking + Timeline Chart</span></div>'
        '<div class="vl-rib-item"><strong>Audit Export &amp; Privacy</strong><span>SHA-256 PDF · 30m Auto-Delete</span></div>'
        '</div>'
    )

    with gr.Tabs():
        # ---------------- IMAGE ----------------
        with gr.Tab("Image"):
            with gr.Row():
                with gr.Column(scale=1):
                    img_in = gr.Image(type="filepath", label="Upload image (JPG, PNG, WEBP · max 15 MB)")
                    with gr.Accordion("Advanced options", open=False):
                        chk_sal = gr.Checkbox(value=True, label="Highlight suspicious regions (saliency heatmap)")
                        chk_faces = gr.Checkbox(value=True, label="Detect and re-score faces separately")
                    btn_img = gr.Button("Analyze image", variant="primary", size="lg")
                with gr.Column(scale=1):
                    img_guide = gr.HTML(
                        _guide_card_html(
                            "Image Forensics Pipeline",
                            "Face annotations, AI-attention heatmap, JPEG compression (ELA), 2D FFT spectrum & sensor noise residual.",
                        )
                    )
                    with gr.Group(visible=False) as img_result_top:
                        img_card = gr.HTML()
                        img_pdf = gr.File(label="Download Forensic PDF Report")

            with gr.Group(visible=False) as img_result_details:
                gr.HTML('<div class="vl-section-label">Visual Forensic Evidence</div>')
                with gr.Row():
                    img_ann = gr.Image(label="Faces & framing", interactive=False)
                    img_hm = gr.Image(label="Suspicious regions heatmap", interactive=False)
                with gr.Row():
                    img_ela = gr.Image(label="Compression map (ELA)", interactive=False)
                    img_fft = gr.Image(label="Frequency spectrum (FFT)", interactive=False)
                with gr.Row():
                    img_noise = gr.Image(label="Noise residual map", interactive=False)
                with gr.Accordion("Technical breakdown & signal checks", open=False):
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
                        vid_audio = gr.Checkbox(value=True, label="Also check embedded audio track for voice cloning")
                    btn_vid = gr.Button("Analyze video", variant="primary", size="lg")
                with gr.Column(scale=1):
                    vid_guide = gr.HTML(
                        _guide_card_html(
                            "Multimodal Video Pipeline",
                            "Temporal manipulation timeline chart, peak-risk annotated frame, saliency heatmap, audio spectrogram & keyframes.",
                        )
                    )
                    with gr.Group(visible=False) as vid_result_top:
                        vid_card = gr.HTML()
                        vid_pdf = gr.File(label="Download Forensic PDF Report")

            with gr.Group(visible=False) as vid_result_details:
                gr.HTML('<div class="vl-section-label">Temporal Risk Timeline &amp; Evidence</div>')
                vid_timeline = gr.Image(label="Frame-by-frame risk timeline", interactive=False)
                with gr.Row():
                    vid_ann = gr.Image(label="Peak-risk keyframe (faces)", interactive=False)
                    vid_hm = gr.Image(label="Keyframe saliency heatmap", interactive=False)
                with gr.Row():
                    vid_spec = gr.Image(label="Embedded audio spectrogram", interactive=False)
                    vid_gallery = gr.Gallery(label="Sampled timeline frames", columns=3, height="auto")
                with gr.Accordion("Technical breakdown & temporal stats", open=False):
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
                with gr.Column(scale=1):
                    aud_in = gr.Audio(type="filepath", label="Upload audio (WAV, MP3, FLAC, M4A, OGG · max 40 MB)")
                    btn_aud = gr.Button("Analyze audio", variant="primary", size="lg")
                with gr.Column(scale=1):
                    aud_guide = gr.HTML(
                        _guide_card_html(
                            "3-Model Audio Ensemble",
                            "AST-ASVspoof5 + XLSR-53 multilingual (incl. Hindi & modern TTS) + Wav2Vec2-v2, Mel-scale spectrogram & waveform.",
                        )
                    )
                    with gr.Group(visible=False) as aud_result_top:
                        aud_card = gr.HTML()
                        aud_pdf = gr.File(label="Download Forensic PDF Report")

            with gr.Group(visible=False) as aud_result_details:
                gr.HTML('<div class="vl-section-label">Spectral &amp; Waveform Evidence</div>')
                with gr.Row():
                    aud_spec = gr.Image(label="Log-Mel spectrogram (Mel-scale Hz)", interactive=False)
                    aud_wave = gr.Image(label="Waveform risk regions", interactive=False)
                with gr.Accordion("Technical breakdown & acoustic checks", open=False):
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
                "### Open-Weight Detection Stack\n"
                "VeriLens AI combines six diverse open-source neural architectures with classical image/audio forensics. "
                "No single model is infallible — ensemble agreement highlights uncertainty honestly.\n\n"
                "*Tip: Sign in to a free Hugging Face account for a larger daily ZeroGPU quota.*"
            )
            gr.Dataframe(
                headers=["Model", "Modality", "Architecture", "Weights", "License", "Status"],
                value=model_rows,
                interactive=False,
            )
            gr.Markdown(
                "### Enterprise SaaS Repository\n"
                "The full repository ships a custom **React 19 + TypeScript SaaS website** (marketing site, authentication, "
                "scoped `vl_live_` API keys, `/api/v1/*` REST API, rate limiting, security headers, live webcam monitor, "
                "analytics dashboard, Docker setup, and PyTorch `timm` training/evaluation scripts): "
                "[**github.com/Anurag637/Deepfake-Detection**](https://github.com/Anurag637/Deepfake-Detection)\n\n"
                "### Limitations & Responsible Use\n"
                "Automated deepfake detection is probabilistic and must **not** be used as standalone legal or journalistic proof."
            )

    gr.HTML(
        '<div class="vl-footer">'
        '<span>Ephemeral demo storage — files auto-delete after 30 min. Do not upload confidential media.</span>'
        '<span>VeriLens AI by Anurag Pandey · <a href="https://github.com/Anurag637/Deepfake-Detection" target="_blank" rel="noreferrer">GitHub</a> · MIT License</span>'
        '</div>'
    )

if __name__ == "__main__":
    demo.queue(max_size=12).launch(**_launch_kwargs)
