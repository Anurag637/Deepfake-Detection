"""VeriLens AI v2.0 — Free Hugging Face Spaces (Gradio SDK / ZeroGPU) Studio."""

from __future__ import annotations

import os
import sys
import tempfile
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

import inspect
import gradio as gr  # noqa: E402
from PIL import Image  # noqa: E402

# Optional ZeroGPU decorator support
try:
    import spaces  # type: ignore

    _gpu_decorator = spaces.GPU(duration=120)
except Exception:
    def _gpu_decorator(fn):
        return fn

import torch  # noqa: E402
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


def _format_summary_md(res) -> str:
    icon = (
        "🟢"
        if res.verdict == "Authentic"
        else "🟡"
        if res.verdict == "Suspicious"
        else "🟣"
        if res.verdict == "Inconclusive"
        else "🔴"
    )
    lines = [
        f"## {icon} Verdict: **{res.verdict}**",
        f"- **Authenticity Score:** `{res.authenticity_score:.1f} / 100`",
        f"- **Fake Probability:** `{res.fake_probability * 100:.1f}%`",
        f"- **Confidence / Agreement:** `{res.confidence * 100:.0f}%` / `{res.agreement_score * 100:.0f}%`",
        f"- **SHA-256 Digest:** `{res.sha256_hash}`",
        f"- **Processing Time:** `{res.processing_ms} ms`",
        "",
        f"> {res.summary}",
        "",
    ]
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
    if res.findings:
        lines.append("### Key Forensic Findings")
        for f in res.findings:
            lines.append(f"- **[{f.severity.upper()} / {f.source}]** {f.title} — {f.detail}")
    return "\n".join(lines)


@_gpu_decorator
def analyze_image_ui(file_path: str | None, enable_saliency: bool, enable_faces: bool):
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

    md = _format_summary_md(res)
    annotated = _load_artifact_image(res.id, res.artifacts.get("annotated")) or _load_artifact_image(
        res.id, res.artifacts.get("original")
    )
    heatmap = _load_artifact_image(res.id, res.artifacts.get("heatmap"))
    ela = _load_artifact_image(res.id, res.artifacts.get("ela"))
    fft = _load_artifact_image(res.id, res.artifacts.get("fft"))
    pdf_path = _save_pdf_temp(res)
    return md, annotated, heatmap, ela, fft, pdf_path


@_gpu_decorator
def analyze_audio_ui(file_path: str | None):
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

    md = _format_summary_md(res)
    spec = _load_artifact_image(res.id, res.artifacts.get("spectrogram"))
    wave = _load_artifact_image(res.id, res.artifacts.get("waveform"))
    pdf_path = _save_pdf_temp(res)
    return md, spec, wave, pdf_path


@_gpu_decorator
def analyze_video_ui(file_path: str | None, max_frames: int, check_audio: bool):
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

    md = _format_summary_md(res)
    if res.temporal:
        md += (
            f"\n\n### Temporal Summary\n"
            f"- **Sampled Frames:** `{res.temporal.frames_sampled}` "
            f"| **Faces In:** `{res.temporal.faces_detected_frames}` "
            f"| **Peak:** `{res.temporal.max_fake_prob * 100:.1f}%` at `{res.temporal.peak_timestamp_sec:.1f}s` "
            f"| **Flicker Index:** `{res.temporal.temporal_flicker_score:.3f}`"
        )
    annotated = _load_artifact_image(res.id, res.artifacts.get("annotated")) or _load_artifact_image(
        res.id, res.artifacts.get("original")
    )
    heatmap = _load_artifact_image(res.id, res.artifacts.get("heatmap"))
    spec = _load_artifact_image(res.id, res.artifacts.get("spectrogram"))
    pdf_path = _save_pdf_temp(res)
    return md, annotated, heatmap, spec, pdf_path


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
  background: linear-gradient(135deg, #070b14 0%, #0d182d 60%, #0b2239 100%);
  border: 1px solid #24324d;
  border-radius: 16px;
  padding: 22px 26px;
  margin-bottom: 14px;
}
.vl-hero h1 { color: #f8fafc; margin: 0 0 6px 0; font-size: 1.75rem; }
.vl-hero p { color: #cbd5e1; margin: 0; font-size: 0.95rem; }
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
          <span class="vl-badge">VERILENS AI v2.0 · FREE MULTIMODAL EDITION</span>
          <h1>🛡️ VeriLens AI — Deepfake Forensics Studio</h1>
          <p>4-model Vision Ensemble (CVPR 2025 CommunityForensics · SigLIP-512 · ViT-v2 · Swin-SDXL) + YuNet Face Forensics + Wav2Vec2 Audio Spoof + ELA / 2D FFT / Saliency + PDF Reports.</p>
        </div>
        """
    )

    with gr.Tabs():
        with gr.Tab("🖼️ Image Forensics"):
            with gr.Row():
                with gr.Column(scale=1):
                    img_in = gr.Image(type="filepath", label="Upload Image (JPG, PNG, WEBP)")
                    with gr.Row():
                        chk_sal = gr.Checkbox(value=True, label="Gradient×Input Saliency Heatmap")
                        chk_faces = gr.Checkbox(value=True, label="YuNet Face Crop Scoring")
                    btn_img = gr.Button("🔍 Run Image Forensics", variant="primary")
                with gr.Column(scale=1):
                    img_md = gr.Markdown("Upload an image and click **Run Image Forensics**.")
                    img_pdf = gr.File(label="Download Forensic PDF Report")
            with gr.Row():
                img_ann = gr.Image(label="Original / YuNet Face Boxes")
                img_hm = gr.Image(label="Saliency Heatmap")
                img_ela = gr.Image(label="Error Level Analysis (ELA)")
                img_fft = gr.Image(label="2D FFT Frequency Spectrum")
            btn_img.click(
                analyze_image_ui,
                inputs=[img_in, chk_sal, chk_faces],
                outputs=[img_md, img_ann, img_hm, img_ela, img_fft, img_pdf],
            )

        with gr.Tab("🎬 Video + Audio"):
            with gr.Row():
                with gr.Column(scale=1):
                    vid_in = gr.Video(label="Upload Video (MP4, WEBM, MOV)")
                    vid_frames = gr.Slider(4, 32, value=12, step=2, label="Max Sampled Frames")
                    vid_audio = gr.Checkbox(value=True, label="Analyze Embedded Audio Track (Wav2Vec2)")
                    btn_vid = gr.Button("🎬 Run Video Forensics", variant="primary")
                with gr.Column(scale=1):
                    vid_md = gr.Markdown("Upload a short video clip to inspect frames, faces, and audio.")
                    vid_pdf = gr.File(label="Download Forensic PDF Report")
            with gr.Row():
                vid_ann = gr.Image(label="Peak-Risk Keyframe (Annotated)")
                vid_hm = gr.Image(label="Keyframe Saliency")
                vid_spec = gr.Image(label="Embedded Audio Mel-Spectrogram")
            btn_vid.click(
                analyze_video_ui,
                inputs=[vid_in, vid_frames, vid_audio],
                outputs=[vid_md, vid_ann, vid_hm, vid_spec, vid_pdf],
            )

        with gr.Tab("🎙️ Audio / Voice Spoof"):
            with gr.Row():
                with gr.Column(scale=1):
                    aud_in = gr.Audio(type="filepath", label="Upload Audio (WAV, MP3, FLAC, M4A, OGG)")
                    btn_aud = gr.Button("🎙️ Run Voice Spoof Detection", variant="primary")
                with gr.Column(scale=1):
                    aud_md = gr.Markdown("Upload a voice clip to inspect with Wav2Vec2-v2 at 16 kHz mono.")
                    aud_pdf = gr.File(label="Download Forensic PDF Report")
            with gr.Row():
                aud_spec = gr.Image(label="Log-Mel Spectrogram (Mel Scale Hz)")
                aud_wave = gr.Image(label="Waveform & Spoof Risk Regions")
            btn_aud.click(
                analyze_audio_ui,
                inputs=[aud_in],
                outputs=[aud_md, aud_spec, aud_wave, aud_pdf],
            )

        with gr.Tab("🧠 Models & About"):
            gr.Markdown(
                "### Open-Weight Pretrained Model Stack\n"
                "Full source code (including the React 19 SaaS website, FastAPI REST API, API Keys, Analytics Dashboard, "
                "Docker setup & PyTorch `timm` training CLI) is available on GitHub: "
                "[**Anurag637/Deepfake-Detection**](https://github.com/Anurag637/Deepfake-Detection)."
            )
            gr.Dataframe(
                headers=["Model", "Modality", "Architecture", "Size", "License", "Status"],
                value=model_rows,
                interactive=False,
            )
            gr.Markdown(
                "> **Ethical Use & Limitations:** All predictions are probabilistic estimates and must **not** be treated as standalone legal or journalistic proof. "
                "Built by **Anurag Pandey (@Anurag637)** · MIT License."
            )

if __name__ == "__main__":
    demo.queue(max_size=12).launch(**_launch_kwargs)
