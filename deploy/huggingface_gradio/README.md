---
title: VeriLens AI — Deepfake Forensics Studio
emoji: 🛡️
colorFrom: blue
colorTo: indigo
sdk: gradio
app_file: app.py
license: mit
pinned: true
short_description: Multimodal deepfake detection (image, video, audio, PDF)
---

# VeriLens AI — Multimodal Deepfake Forensics Studio

100% free Gradio edition of **[Anurag637/Deepfake-Detection](https://github.com/Anurag637/Deepfake-Detection)** — combining:
- **4-Model Vision Ensemble:** `CommunityForensics-DeepfakeDet-ViT` (CVPR 2025), `SigLIP-512`, `ViT-v2`, and `Swin-SDXL`
- **Face-Crop Forensics:** OpenCV YuNet CNN face isolation & independent re-scoring
- **Audio / Voice Spoof Detection:** `Wav2Vec2-v2` (16 kHz) via PyAV (zero external FFmpeg required)
- **Explainability & Signal Maps:** Real PyTorch Gradient×Input saliency heatmap, JPEG ELA, 2D FFT spectrum, residual noise & EXIF/C2PA/AI markers
- **Audit Export:** Downloadable ReportLab **PDF** & JSON forensic dossiers

> **Disclaimer:** Automated deepfake detection is probabilistic and must not be used as standalone legal or evidentiary proof.
