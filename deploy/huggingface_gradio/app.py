"""VeriLens AI v2.0 — Free Hugging Face Spaces (Gradio SDK / ZeroGPU) Studio.

Includes:
- Tight per-modality ZeroGPU duration budgets (Image 30s, Audio 25s, Video 60s)
- Automatic /tmp artifact & PDF cleanup to prevent disk exhaustion on public Spaces
- 5 visual forensic maps (Annotated Faces, Saliency Heatmap, ELA, 2D FFT, Noise Residual)
- Video keyframe gallery + temporal summary + embedded Wav2Vec2 audio check
- Audio acoustic indicators table + Mel-scale spectrogram + waveform
- Custom SaaS-style verdict cards, agreement/inconclusive explanation & privacy notice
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

# Configure writable cache/data paths before importing backend modules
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
from PIL import Image  # noqa: E402

try:
    import spaces  # type: ignore

    def _gpu_decorator(seconds: int):
        return spaces.GPU(duration=seconds)
except Exception:
    def _gpu_decorator(_seconds: int):
        def _wrap(fn):
            return fn
        return _wrap

from app.core.config import MODEL_SPECS, settings  # noqa: E402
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

settings.ensure_dirs()
init_db()


def _sync_device() -> None:
    """Re-check CUDA inside @spaces.GPU calls (ZeroGPU attaches GPU only at inference time)."""
    if torch.cuda.is_available() and registry.device.type != "cuda":
        registry.device = torch.device("cuda:0")
        registry.gpu_name = torch.cuda.get_device_name(0)


def _cleanup_old_temp_files(max_age_sec: int = 1800) -> None:
    """Delete ephemeral artifacts and generated PDFs older than 30 min on public Spaces."""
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
        return "#10b981", "rgba(16,185,129,0.14)", "✅"
    if verdict == "Suspicious":
        return "#f59e0b", "rgba(245,158,11,0.14)", "⚠️"
    if verdict == "Inconclusive":
        return "#818cf8", "rgba(99,102,241,0.16)", "🟣"
    return "#ef4444", "rgba(239,68,68,0.15)", "🚨"


def _render_verdict_card(res) -> str:
    accent, bg, icon = _verdict_palette(res.verdict)
    verdict_esc = html.escape(res.verdict)
    summary_esc = html.escape(res.summary)
    reason_html = ""
    if res.verdict == "Inconclusive":
        reason_html = (
            '<div class="vl-note">'
            "<strong>Why Inconclusive?</strong> Ensemble architectures disagreed strongly on this media "
            f"(consensus {res.agreement_score * 100:.0f}%). Inspect the model breakdown &amp; forensic maps below "
            "before drawing conclusions."
            "</div>"
        )
    return f"""
    <div class="vl-verdict-card" style="border-color:{accent}; background:{bg};">
      <div class="vl-verdict-top">
        <span class="vl-verdict-pill" style="background:{accent};">{icon} {verdict_esc.upper()}</span>
        <span class="vl-latency">{res.processing_ms} ms</span>
      </div>
      <div class="vl-kpis">
        <div class="vl-kpi"><span>Authenticity</span><strong>{res.authenticity_score:.1f}/100</strong></div>
        <div class="vl-kpi"><span>Fake Prob</span><strong>{res.fake_probability * 100:.1f}%</strong></div>
        <div class="vl-kpi"><span>Confidence</span><strong>{res.confidence * 100:.0f}%</strong></div>
        <div class="vl-kpi"><span>Consensus</span><strong>{res.agreement_score * 100:.0f}%</strong></div>
      </div>
      <p class="vl-summary">{summary_esc}</p>
      {reason_html}
    </div>
    """


def _format_details_md(res) -> str:
    lines = [f"**SHA-256 Digest:** `{res.sha256_hash}`", ""]
    all_models = res.model_scores + res.audio_model_scores
    if all_models:
        lines.append("### Neural Ensemble Breakdown")
        lines.append("| Model | Modality | Fake % | Label | Latency |")
        lines.append("|---|---|---:|---|---:|")
        for m in all_models:
            fp_str = f"{m.fake_probability * 100:.1f}%" if not m.error else "ERR"
            lines.append(
                f"| {m.display_name} | {m.modality.upper()} | {fp_str} | {m.predicted_label} | {m.latency_ms} ms |"
            )
        lines.append("")

    if res.image_forensics and res.image_forensics.indicators:
        lines.append("### Classical Signal Indicators")
        lines.append("| Signal | Value | Status | Interpretation |")
        lines.append("|---|---:|---|---|")
        for ind in res.image_forensics.indicators:
            val_txt = f"{ind.value} {ind.unit}".strip()
            lines.append(f"| {ind.name} | `{val_txt}` | **{ind.status.upper()}** | {ind.interpretation} |")
        lines.append("")

    if res.audio_forensics and res.audio_forensics.indicators:
        lines.append("### Acoustic Forensics Indicators")
        lines.append("| Signal | Value | Status | Interpretation |")
        lines.append("|---|---:|---|---|")
        for ind in res.audio_forensics.indicators:
            val_txt = f"{ind.value} {ind.unit}".strip()
            lines.append(f"| {ind.name} | `{val_txt}` | **{ind.status.upper()}** | {ind.interpretation} |")
        lines.append("")

    if res.findings:
        lines.append("### Key Forensic Findings")
        for f in res.findings:
            lines.append(f"- **[{f.severity.upper()} / {f.source}]** {f.title} — {f.detail}")
    return "\n".join(lines)


@_gpu_decorator(30)
def analyze_image_ui(file_path: str | None, enable_saliency: bool, enable_faces: bool):
    _cleanup_old_temp_files()
    _sync_device()
    p = _extract_path(file_path)
    if not p or not p.exists():
        raise gr.Error("Please upload an image first.")
    cfg = default_settings_payload().model_copy(
        update={"enable_saliency": enable_saliency, "analyze_faces": enable_faces}
    )
    db = SessionLocal()
    try:
        res = run_image_analysis(
            db,
            raw_bytes=p.read_bytes(),
            filename=p.name,
            mime_type="image/jpeg",
            user_settings=cfg,
            persist=False,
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
    return card, md, annotated, heatmap, ela, fft, noise, pdf_path


@_gpu_decorator(25)
def analyze_audio_ui(file_path: str | None):
    _cleanup_old_temp_files()
    _sync_device()
    p = _extract_path(file_path)
    if not p or not p.exists():
        raise gr.Error("Please upload an audio file first.")
    cfg = default_settings_payload()
    db = SessionLocal()
    try:
        res = run_audio_analysis(
            db,
            raw_bytes=p.read_bytes(),
            filename=p.name,
            mime_type="audio/wav",
            user_settings=cfg,
        )
    finally:
        db.close()

    card = _render_verdict_card(res)
    md = _format_details_md(res)
    spec = _load_artifact_image(res.id, res.artifacts.get("spectrogram"))
    wave = _load_artifact_image(res.id, res.artifacts.get("waveform"))
    pdf_path = _save_pdf_temp(res)
    return card, md, spec, wave, pdf_path


@_gpu_decorator(60)
def analyze_video_ui(file_path: str | None, max_frames: int, check_audio: bool):
    _cleanup_old_temp_files()
    _sync_device()
    p = _extract_path(file_path)
    if not p or not p.exists():
        raise gr.Error("Please upload a video file first.")
    cfg = default_settings_payload().model_copy(
        update={
            "video_max_frames": int(max_frames),
            "analyze_video_audio": bool(check_audio),
        }
    )
    db = SessionLocal()
    try:
        res = run_video_analysis(
            db,
            raw_bytes=p.read_bytes(),
            filename=p.name,
            mime_type="video/mp4",
            user_settings=cfg,
        )
    finally:
        db.close()

    card = _render_verdict_card(res)
    md = _format_details_md(res)
    keyframes = []
    if res.temporal:
        md = (
            f"### Temporal Summary\n"
            f"- **Sampled Frames:** `{res.temporal.frames_sampled}` "
            f"| **Faces In:** `{res.temporal.faces_detected_frames}` "
            f"| **Mean:** `{res.temporal.mean_fake_prob * 100:.1f}%` "
            f"| **P90:** `{res.temporal.p90_fake_prob * 100:.1f}%` "
            f"| **Peak:** `{res.temporal.max_fake_prob * 100:.1f}%` at `{res.temporal.peak_timestamp_sec:.1f}s` "
            f"| **Flicker:** `{res.temporal.temporal_flicker_score:.3f}`\n\n"
        ) + md
        for kf in res.temporal.frames:
            if kf.keyframe_artifact:
                im = _load_artifact_image(res.id, kf.keyframe_artifact)
                if im is not None:
                    keyframes.append((im, f"t={kf.timestamp_sec:.1f}s · {kf.fake_probability * 100:.0f}% fake"))

    annotated = _load_artifact_image(res.id, res.artifacts.get("annotated")) or _load_artifact_image(
        res.id, res.artifacts.get("original")
    )
    heatmap = _load_artifact_image(res.id, res.artifacts.get("heatmap"))
    spec = _load_artifact_image(res.id, res.artifacts.get("spectrogram"))
    pdf_path = _save_pdf_temp(res)
    return card, md, annotated, heatmap, spec, keyframes, pdf_path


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
.vl-hero {
  background: linear-gradient(135deg, #070b14 0%, #0d182d 58%, #0c2640 100%);
  border: 1px solid #24324d;
  border-radius: 16px;
  padding: 22px 26px;
  margin-bottom: 12px;
}
.vl-hero h1 { color: #f8fafc; margin: 0 0 6px 0; font-size: 1.75rem; font-weight: 700; }
.vl-hero p { color: #cbd5e1; margin: 0 0 10px 0; font-size: 0.94rem; line-height: 1.5; }
.vl-hero-links { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }
.vl-hero-link {
  display: inline-block; padding: 4px 12px; border-radius: 8px;
  font-size: 0.78rem; font-weight: 600; text-decoration: none;
  border: 1px solid rgba(56,189,248,0.45); color: #7dd3fc; background: rgba(56,189,248,0.1);
}
.vl-badge {
  display: inline-block;
  background: rgba(56, 189, 248, 0.16);
  border: 1px solid #38bdf8;
  color: #7dd3fc;
  border-radius: 999px;
  padding: 2px 10px;
  font-size: 0.72rem;
  font-weight: 600;
  margin-bottom: 8px;
}
.vl-privacy {
  font-size: 0.78rem; color: #94a3b8;
  border: 1px dashed #334155; border-radius: 10px;
  padding: 7px 12px; margin-bottom: 10px;
}
.vl-verdict-card {
  border: 2px solid #38bdf8;
  border-radius: 14px;
  padding: 16px 18px;
  margin-bottom: 10px;
}
.vl-verdict-top { display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap; }
.vl-verdict-pill {
  color: #06131f; font-weight: 800; font-size: 0.85rem;
  letter-spacing: 0.04em; padding: 4px 12px; border-radius: 999px;
}
.vl-latency { font-family: monospace; font-size: 0.78rem; opacity: 0.8; }
.vl-kpis {
  display: grid; grid-template-columns: repeat(auto-fit, minmax(110px, 1fr));
  gap: 8px; margin: 12px 0;
}
.vl-kpi {
  background: rgba(15, 23, 42, 0.45); border: 1px solid rgba(148, 163, 184, 0.25);
  border-radius: 10px; padding: 8px 10px; text-align: center;
}
.vl-kpi span { display: block; font-size: 0.68rem; text-transform: uppercase; letter-spacing: 0.04em; opacity: 0.78; }
.vl-kpi strong { font-size: 1.05rem; font-family: monospace; }
.vl-summary { margin: 6px 0 0 0; font-size: 0.86rem; line-height: 1.45; }
.vl-note {
  margin-top: 10px; padding: 8px 11px; border-radius: 8px;
  background: rgba(99, 102, 241, 0.16); border-left: 3px solid #818cf8;
  font-size: 0.8rem; line-height: 1.4;
}
"""

theme = gr.themes.Soft(primary_hue="sky", neutral_hue="slate")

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
        """
        <div class="vl-hero">
          <span class="vl-badge">VERILENS AI v2.0 · FREE ZEROGPU MULTIMODAL EDITION</span>
          <h1>🛡️ VeriLens AI — Deepfake Forensics Studio</h1>
          <p>4-model Vision Ensemble (CVPR 2025 CommunityForensics · SigLIP-512 · ViT-v2 · Swin-SDXL) + YuNet Face Forensics + Wav2Vec2 Audio Spoof + Saliency / ELA / 2D FFT / Noise + PDF Dossiers.</p>
          <div class="vl-hero-links">
            <a class="vl-hero-link" href="https://github.com/Anurag637/Deepfake-Detection" target="_blank" rel="noreferrer">⭐ Full React 19 SaaS + REST API on GitHub</a>
            <span style="color:#94a3b8;font-size:0.76rem;">Tip: Sign in to Hugging Face for higher free ZeroGPU daily quota.</span>
          </div>
        </div>
        <div class="vl-privacy">
          🔒 <strong>Privacy Notice:</strong> This public demo processes files in ephemeral temp storage (auto-cleared after 30 min). Please do not upload confidential or private personal media. For 100% private local GPU hosting, run the full SaaS repo locally.
        </div>
        """
    )

    with gr.Tabs():
        with gr.Tab("🖼️ Image Forensics"):
            with gr.Row():
                with gr.Column(scale=1):
                    img_in = gr.Image(type="filepath", label="Upload Image (JPG, PNG, WEBP)")
                    with gr.Row():
                        chk_sal = gr.Checkbox(value=True, label="Gradient×Input Saliency")
                        chk_faces = gr.Checkbox(value=True, label="YuNet Face Crop Scoring")
                    btn_img = gr.Button("🔍 Run Image Forensics", variant="primary")
                with gr.Column(scale=1):
                    img_card = gr.HTML()
                    img_pdf = gr.File(label="Download Forensic PDF Report")
            img_md = gr.Markdown("Upload any photo or AI-generated image and click **Run Image Forensics**.")
            # Responsive 2x2 + 1 layout (clean on both desktop & mobile!)
            with gr.Row():
                img_ann = gr.Image(label="Original / YuNet Face Boxes")
                img_hm = gr.Image(label="Gradient×Input Saliency Heatmap")
            with gr.Row():
                img_ela = gr.Image(label="Error Level Analysis (ELA)")
                img_fft = gr.Image(label="2D FFT Frequency Spectrum")
            with gr.Row():
                img_noise = gr.Image(label="High-Pass Noise Residual Map")
            btn_img.click(
                analyze_image_ui,
                inputs=[img_in, chk_sal, chk_faces],
                outputs=[img_card, img_md, img_ann, img_hm, img_ela, img_fft, img_noise, img_pdf],
            )

        with gr.Tab("🎬 Video + Audio"):
            with gr.Row():
                with gr.Column(scale=1):
                    vid_in = gr.Video(label="Upload Video (MP4, WEBM, MOV — short clips work fastest)")
                    vid_frames = gr.Slider(4, 24, value=10, step=2, label="Max Sampled Frames")
                    vid_audio = gr.Checkbox(value=True, label="Analyze Embedded Audio Track (Wav2Vec2)")
                    btn_vid = gr.Button("🎬 Run Video Forensics", variant="primary")
                with gr.Column(scale=1):
                    vid_card = gr.HTML()
                    vid_pdf = gr.File(label="Download Forensic PDF Report")
            vid_md = gr.Markdown("Upload a short video clip to inspect frames, faces, temporal consistency, and audio.")
            with gr.Row():
                vid_ann = gr.Image(label="Peak-Risk Keyframe (Annotated)")
                vid_hm = gr.Image(label="Keyframe Saliency")
            with gr.Row():
                vid_spec = gr.Image(label="Embedded Audio Mel-Spectrogram")
                vid_gallery = gr.Gallery(label="Sampled Keyframe Timeline", columns=3, height="auto")
            btn_vid.click(
                analyze_video_ui,
                inputs=[vid_in, vid_frames, vid_audio],
                outputs=[vid_card, vid_md, vid_ann, vid_hm, vid_spec, vid_gallery, vid_pdf],
            )

        with gr.Tab("🎙️ Audio / Voice Spoof"):
            with gr.Row():
                with gr.Column(scale=1):
                    aud_in = gr.Audio(type="filepath", label="Upload Audio (WAV, MP3, FLAC, M4A, OGG)")
                    btn_aud = gr.Button("🎙️ Run Voice Spoof Detection", variant="primary")
                with gr.Column(scale=1):
                    aud_card = gr.HTML()
                    aud_pdf = gr.File(label="Download Forensic PDF Report")
            aud_md = gr.Markdown("Upload a voice clip to inspect with Wav2Vec2-v2 at 16 kHz mono.")
            with gr.Row():
                aud_spec = gr.Image(label="Log-Mel Spectrogram (Mel Scale Hz)")
                aud_wave = gr.Image(label="Waveform & Spoof Risk Regions")
            btn_aud.click(
                analyze_audio_ui,
                inputs=[aud_in],
                outputs=[aud_card, aud_md, aud_spec, aud_wave, aud_pdf],
            )

        with gr.Tab("🧠 Models & About"):
            gr.Markdown(
                "### Open-Weight Pretrained Model Stack\n"
                "This public Space hosts the free Gradio inference edition. The full **React 19 SaaS website** "
                "(multi-user Auth, `vl_live_` API keys, `/api/v1/*` REST API, Analytics Dashboard, Case History, Docker & PyTorch `timm` training CLI) "
                "is available at [**Anurag637/Deepfake-Detection**](https://github.com/Anurag637/Deepfake-Detection)."
            )
            gr.Dataframe(
                headers=["Model", "Modality", "Architecture", "Size", "License", "Status"],
                value=model_rows,
                interactive=False,
            )
            gr.Markdown(
                "> **Ethical Use & Limitations:** Automated deepfake detection produces probabilistic indicators and must **not** be treated as standalone legal or journalistic proof. "
                "Heavy compression, low resolution, or unseen generative models may cause disagreement across detectors. "
                "Built by **Anurag Pandey (@Anurag637)** · MIT License."
            )

if __name__ == "__main__":
    demo.queue(max_size=12).launch(**_launch_kwargs)
