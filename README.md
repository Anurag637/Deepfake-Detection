# VeriLens AI — Multimodal Deepfake Forensics SaaS Studio

> Full-stack, local-first SaaS platform for detecting deepfake **images, videos, audio clips, and live webcam streams** — powered by a multi-architecture pretrained neural ensemble (CVPR 2025), classical signal forensics, explainability heatmaps, developer REST API keys, analytics dashboards, and PDF evidence dossiers.

![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white)
![React 19](https://img.shields.io/badge/React-19-61DAFB?logo=react&logoColor=0f172a)
![PyTorch CUDA](https://img.shields.io/badge/PyTorch-CUDA%20fp16-EE4C2C?logo=pytorch&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-10b981)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-Hugging%20Face%20Spaces-ffd21e?logo=huggingface&logoColor=0f172a)](https://shiva-1pandey-verilens-ai.hf.space)

**Live Demo:** https://shiva-1pandey-verilens-ai.hf.space *(Free ZeroGPU Multimodal Edition)*
               https://deepfake-detection-steel.vercel.app/

Upgraded from the original v1.0 first-year 2-layer grayscale Keras CNN + Streamlit prototype (`Anurag637/Deepfake-Detection`) into **VeriLens AI v2.0** — a complete, production-structured multimodal forensics platform.

---

## Key Capabilities

### SaaS Platform & Developer API
- **Public Marketing Landing Page** — Hero, 4-stage pipeline overview, bento capability matrix, transparent open-weight model table, sandbox deployment tiers, tabbed API code snippets (`cURL`, `Python`, `JavaScript`), and accessible FAQ accordion.
- **Multi-User Authentication & Workspaces** — Salted `bcrypt` password hashing, signed HS256 JWT tokens + `HttpOnly; SameSite=Lax` cookies, Sign Up / Sign In, and **1-Click Demo Workspace**.
- **Scoped Developer API Keys (`vl_live_*`)** — SHA-256 hashed at rest, plaintext revealed once, instant revocation, per-key request counter, and versioned **`/api/v1/*`** REST endpoints with monthly quota enforcement (`429 Too Many Requests`).
- **Live Analytics Dashboard** — SQL-aggregated daily scan volume vs. flagged detections (`Recharts`), verdict distribution, recent cases, and live GPU/model health.
- **Sandbox Workspace Plans** — Self-hosted tier switcher (`Starter`: 50/mo, `Pro Studio`: 1,000/mo, `Enterprise`: 25,000/mo) for testing quota UX without payment collection.
- **Case History & Evidence Vault** — Searchable, filterable, sortable responsive table, starring, analyst notes, SHA-256 chain-of-custody digests, and one-click **ReportLab PDF** & **JSON** exports.

### Multimodal Deepfake Detection & Digital Forensics
- **Multi-Architecture Vision Ensemble** — Combines four diverse architectures running in `fp16` on CUDA (with CPU fallback) plus ensemble disagreement scoring (`Authentic`, `Inconclusive`, `Suspicious`, `Likely Manipulated`).
- **Face-Crop Isolation (YuNet CNN)** — Uses OpenCV `FaceDetectorYN` (YuNet CNN, with Haar cascade fallback for OpenCV 4.x) to crop and independently re-score padded face regions to expose localized face swaps.
- **Video Temporal + Audio Track Analysis** — Decoded natively with **PyAV** (zero external FFmpeg binary required): adaptive keyframe sampling, per-frame risk timeline, P90/peak scoring, flicker index, and embedded voice track extraction.
- **Audio / Voice Spoof Detection** — 16 kHz mono sliding-window `Wav2Vec2` evaluation with Log-Mel spectrogram, waveform risk shading, bandwidth cutoff, spectral flatness, and clipping metrics.
- **Classical Image Forensics & Explainability** — Real PyTorch **Gradient×Input saliency heatmap**, JPEG **Error Level Analysis (ELA)**, **2D FFT radial spectrum & periodic peak checks**, high-pass **noise residual consistency**, and **EXIF / C2PA / AI-software marker scanning**.
- **Live Webcam Monitor** — Browser `getUserMedia` periodic frame scoring with live rolling telemetry chart and optional snapshot archiving.
- **Custom Training & Evaluation CLI (`src/`)** — PyTorch + `timm` fine-tuning (`AMP fp16`, cosine LR, JPEG/blur augmentation, early stopping), evaluation (`Accuracy`, `Precision`, `Recall`, `F1`, `ROC-AUC`, `EER`, confusion matrix & ROC plots), and standalone CLI detectors.

---

## System Architecture

```mermaid
flowchart LR
    U["User / Developer Client"] --> FE["React 19 + TypeScript + Vite SPA"]
    U --> API["REST API /api/v1/* (vl_live_ API Key)"]
    FE --> BE["FastAPI Backend"]
    API --> BE
    BE --> AUTH["Auth (bcrypt + HS256 JWT) & Quota Guard"]
    BE --> PIPE["Multimodal Forensic Pipeline"]
    PIPE --> VIS["Vision Ensemble (CF-ViT · SigLIP-512 · ViT-v2 · Swin-SDXL)"]
    PIPE --> FACE["YuNet CNN Face Crop Scoring"]
    PIPE --> AUD["PyAV 16 kHz → Wav2Vec2 Audio Spoof"]
    PIPE --> SIG["Classical Forensics (ELA · 2D FFT · Noise · EXIF/C2PA)"]
    PIPE --> XAI["Gradient×Input Saliency Heatmap"]
    PIPE --> DB[("SQLite + SHA-256 Artifacts")]
    PIPE --> PDF["ReportLab PDF & JSON Export"]
```

---

## Pretrained Model Stack (Transparent Provenance)

Rather than publishing unverified accuracy claims, VeriLens AI uses audited, publicly downloadable Hugging Face models (all non-gated). You can enable/disable models, adjust ensemble weights, or preload them into VRAM directly from **Models & Lab** and **Settings**.

| Model | Modality | Architecture | Size | License | Role |
|---|---|---|---|---|---|
| [`buildborderless/CommunityForensics-DeepfakeDet-ViT`](https://huggingface.co/buildborderless/CommunityForensics-DeepfakeDet-ViT) | Image / Video | ViT-Small (384×384, single-logit sigmoid) | 83.2 MB | MIT | CVPR 2025 detector trained across 4,803 GAN/diffusion generators |
| [`prithivMLmods/deepfake-detector-model-v1`](https://huggingface.co/prithivMLmods/deepfake-detector-model-v1) | Image / Video | SigLIP-Base-Patch16-512 | 354.4 MB | Apache-2.0 | High-resolution semantic & synthetic media detection |
| [`prithivMLmods/Deep-Fake-Detector-v2-Model`](https://huggingface.co/prithivMLmods/Deep-Fake-Detector-v2-Model) | Image / Video | ViT-Base-Patch16-224 | 327.3 MB | Apache-2.0 | Portrait blending, lighting & face-swap realism cues |
| [`Organika/sdxl-detector`](https://huggingface.co/Organika/sdxl-detector) | Image / Video | Swin Transformer | 331.4 MB | CC-BY-NC-3.0 | Diffusion & SDXL synthetic art detection *(research/edu)* |
| [`MelodyMachine/Deepfake-audio-detection-V2`](https://huggingface.co/MelodyMachine/Deepfake-audio-detection-V2) | Audio / Track | Wav2Vec2 (16 kHz) | 360.8 MB | Apache-2.0 | TTS, voice cloning & neural vocoder spoof detection |
| `dima806/deepfake_vs_real_image_detection` *(optional)* | Image | ViT-Base-224 | 327.3 MB | Apache-2.0 | Legacy baseline (disabled by default due to concept drift note) |

*(OpenCV YuNet `opencv/face_detection_yunet` 232 KB ONNX is also fetched automatically for face cropping.)*

---

## Project Structure

```text
Deepfake-Detection/
├── backend/
│   ├── app/
│   │   ├── api/                 # auth, api-keys, analytics, analyze, history, models, settings, v1
│   │   ├── core/                # Pydantic settings, model specs, bcrypt/JWT security, logging
│   │   ├── db/                  # SQLAlchemy 2.0 SQLite engine, safe auto-migration & ORM models
│   │   ├── schemas/             # Strictly typed Pydantic v2 forensic & SaaS schemas
│   │   ├── services/            # Model registry, YuNet face detector, ELA/FFT/noise, saliency, PyAV audio/video, PDF
│   │   └── main.py              # FastAPI app + SPA static serving
│   ├── tests/                   # Automated pytest suite (auth, API keys, forensics, PyAV, PDF, traversal)
│   └── requirements.txt
├── frontend/                    # React 19 + TypeScript + Vite 7 + Tailwind CSS v4 SaaS UI
│   └── src/
│       ├── components/          # VerdictGauge, MediaCompare slider, VideoTimeline, AudioForensicsView, etc.
│       ├── pages/               # Landing, Auth, Dashboard, Analyze, Webcam, History, Developers, Models, Billing, Settings, About
│       ├── lib/                 # Typed API client & format helpers
│       └── types/
├── src/                         # Standalone ML training, evaluation & CLI detection suite
│   ├── train.py                 # Fine-tune any timm backbone with AMP fp16 & deepfake augmentations
│   ├── evaluate.py              # Accuracy, Precision, Recall, F1, ROC-AUC, EER, ROC & confusion matrix plots
│   ├── detect.py                # CLI image forensics
│   ├── video_detect.py          # CLI video + audio forensics
│   └── webcam_detect.py         # CLI OpenCV webcam HUD
├── docs/SAAS_BUILD_PROMPTS.md   # Detailed engineering execution prompts
├── scripts/                     # One-click start.ps1 & start.sh launchers
├── .github/workflows/ci.yml     # GitHub Actions CI (pytest + tsc + vite build)
├── Dockerfile & docker-compose.yml
└── LICENSE                      # MIT
```

---

## Quickstart

### Option 1 — Local Setup (Recommended, GPU or CPU)

```bash
git clone https://github.com/Anurag637/Deepfake-Detection.git
cd Deepfake-Detection

# 1. Create Python virtual environment (recommended on fast local SSD)
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux / macOS:      source .venv/bin/activate

# 2. Install PyTorch (CUDA 12.8 example for NVIDIA GPUs; omit --extra-index-url for CPU)
pip install --extra-index-url https://download.pytorch.org/whl/cu128 torch torchvision
pip install -r backend/requirements.txt

# 3. Build frontend SPA
cd frontend
npm install
npm run build
cd ..

# 4. Launch single-server SaaS studio on http://127.0.0.1:8000
cd backend
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

On Windows, you can also run `./scripts/start.ps1` (or `./scripts/start.ps1 -Dev` for Vite hot reload). Open:
- **SaaS Website & Studio:** `http://127.0.0.1:8000`
- **Interactive Swagger API Docs:** `http://127.0.0.1:8000/docs`

> **Tip:** First analysis automatically downloads the default open-weight Hugging Face models (~1.46 GB total) into your local Hugging Face cache. Subsequent runs load from disk and execute locally in `fp16` on CUDA.

### Option 2 — Docker Compose

```bash
docker compose up --build
```

Then visit `http://127.0.0.1:8000`. Persistent SQLite data and Hugging Face model caches are stored in named Docker volumes.

### Option 3 — Free 24×7 Hosting on Hugging Face Spaces (Docker, 16 GB RAM)

This repo includes a non-root UID 1000, port `7860` compatible `Dockerfile`, `deploy/huggingface/README.md`, and `scripts/deploy_hf.ps1`. See **[docs/DEPLOY_HUGGINGFACE.md](docs/DEPLOY_HUGGINGFACE.md)** for step-by-step instructions.

---

## Developer API Example

1. Sign in (or click **Continue with 1-Click Demo Workspace**) and open **Developer API**.
2. Create a scoped `vl_live_...` API key.
3. Call `/api/v1/analyze/image`:

```bash
curl -X POST http://127.0.0.1:8000/api/v1/analyze/image \
  -H "Authorization: Bearer vl_live_your_api_key" \
  -F "file=@portrait.jpg"
```

```python
import requests

resp = requests.post(
    "http://127.0.0.1:8000/api/v1/analyze/image",
    headers={"Authorization": "Bearer vl_live_your_api_key"},
    files={"file": open("portrait.jpg", "rb")},
)
report = resp.json()
print(report["verdict"], report["authenticity_score"], report["sha256_hash"])
```

---

## Custom Model Training & CLI Suite

```bash
# Fine-tune EfficientNet-B2 / ConvNeXt / ResNet50 / Xception / ViT on your dataset (real/ & fake/)
python src/train.py --dataset ./dataset --model efficientnet_b2 --epochs 12 --batch-size 32

# Evaluate with Accuracy, Precision, Recall, F1, ROC-AUC, EER & plots
python src/evaluate.py --weights ./models/best_efficientnet_b2.pt --dataset ./dataset/val

# Standalone CLI forensics
python src/detect.py --input ./sample.jpg --save
python src/video_detect.py --input ./clip.mp4 --max-frames 24
python src/webcam_detect.py --model community_forensics_vit
```

---

## Running Tests

```bash
pytest backend/tests -v
cd frontend && npm run typecheck && npm run build
```

---

## Ethical Use & Limitations

- VeriLens AI outputs **probabilistic forensic risk indicators**, not definitive legal or evidentiary proof.
- Heavy social-media re-compression, low resolution, extreme lighting, or unseen next-generation synthesis models can affect detector certainty. Always interpret verdicts alongside ensemble agreement, metadata provenance, and human review.
- `Organika/sdxl-detector` carries a `CC-BY-NC-3.0` non-commercial license; disable it in **Settings** before commercial deployment.

---

## Author

**Anurag Pandey** — [@Anurag637](https://github.com/Anurag637)

Licensed under the [MIT License](LICENSE).
