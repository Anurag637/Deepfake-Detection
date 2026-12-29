---
title: VeriLens AI — Deepfake Forensics Studio
emoji: 🛡️
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: true
license: mit
short_description: Multimodal deepfake detection SaaS (image, video, audio, API)
---

# VeriLens AI — Multimodal Deepfake Forensics Studio

Full-stack deepfake detection & digital media forensics platform powered by:
- **Vision Ensemble:** `CommunityForensics-DeepfakeDet-ViT` (CVPR 2025), `SigLIP-512`, `ViT-v2`, and `Swin-SDXL`
- **Face Forensics:** OpenCV YuNet CNN face crop isolation & independent scoring
- **Audio Spoof Detection:** `Wav2Vec2-v2` (16 kHz) via PyAV (zero external FFmpeg required)
- **Classical Forensics & XAI:** Gradient×Input saliency heatmap, JPEG ELA, 2D FFT spectrum, residual noise, EXIF/C2PA markers
- **SaaS Features:** Accounts, scoped `vl_live_` API keys, `/api/v1/*` REST API, analytics dashboard, PDF forensic dossiers

Click **Start Free → Continue with 1-Click Demo Workspace (Pro Plan)** to explore immediately.

> **Note:** First scan downloads the open-weight Hugging Face models into the container cache. Automated detection is probabilistic and is not standalone legal proof.
