---
title: VeriLens AI — Deepfake Forensics Studio
emoji: 🛡️
colorFrom: blue
colorTo: indigo
sdk: gradio
app_file: app.py
license: mit
pinned: true
short_description: Multimodal deepfake forensics (image, video, audio, PDF)
---

# VeriLens AI

Free Hugging Face Spaces (ZeroGPU) edition of **[Anurag637/Deepfake-Detection](https://github.com/Anurag637/Deepfake-Detection)**:

- **Vision ensemble (4 default models):** `CommunityForensics-DeepfakeDet-ViT` (CVPR 2025), `SigLIP-512`, `ViT-v2`, and `Swin-SDXL` (`CC-BY-NC-3.0`, non-commercial)
- **Audio ensemble (3 default models):** `AST-ASVspoof5`, `Wav2Vec2-Large XLSR-53`, and `Wav2Vec2-v2` (via PyAV at 16 kHz mono)
- **Face checks & visual maps:** OpenCV YuNet face detection, saliency heatmap, JPEG ELA, 2D FFT spectrum, and noise residual
- **Export & transparency:** Downloadable PDF summary, SHA-256 digest, C2PA header-byte hint, and per-model agreement

> Higher risk scores mean more signs of manipulation. They are estimates, never proof.
