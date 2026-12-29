# Deploying VeriLens AI to Hugging Face Spaces (100% Free!)

Hugging Face Spaces now marks **Docker SDK** as Paid, while **Gradio SDK** remains **FREE** (including **ZeroGPU Free** or **CPU Basic Free**!).

Use the included **Gradio SDK bundle** in [`deploy/huggingface_gradio/`](../deploy/huggingface_gradio/) — it runs the exact same real `backend/app/services/*` forensic engine (`CF-ViT`, `SigLIP-512`, `ViT-v2`, `Swin-SDXL`, `Wav2Vec2-v2`, YuNet face crops, Gradient×Input saliency, ELA, 2D FFT, PyAV video/audio, and ReportLab PDF export)!

## Step 1 — Create Free Space (Gradio SDK)
1. Open https://huggingface.co/new-space
2. Choose:
   - **Space name:** `verilens-ai`
   - **License:** `mit`
   - **Select the Space SDK:** **Gradio** → **Blank** *(FREE)*
   - **Space hardware:** **ZeroGPU (Free)** *(or CPU Basic Free)*
   - **Visibility:** **Public**
3. Click **Create Space**.

## Step 2 — Push With One Command
```powershell
.\scripts\deploy_hf_gradio.ps1 -SpaceRepo "https://huggingface.co/spaces/<YOUR_HF_USERNAME>/verilens-ai"
```

Example for `shiva-1pandey`:
```powershell
.\scripts\deploy_hf_gradio.ps1 -SpaceRepo "https://huggingface.co/spaces/shiva-1pandey/verilens-ai"
```

*(When Git asks for credentials, use your HF username + a Hugging Face **Write** Access Token from https://huggingface.co/settings/tokens — never paste your account password!)*

## Step 3 — Live URL!
Once built (~2–4 minutes), your free 24×7 public URL is:
`https://<YOUR_HF_USERNAME>-verilens-ai.hf.space`

---

## Alternative: Hosting the Full React 19 SaaS UI for Free
- **Docker SDK** (`Dockerfile` in repo root) works on any VPS, local Docker Compose (`docker compose up --build`), Railway, or HF Paid Spaces.
- For a free instant public link to the **full React SaaS Website** running on your own RTX 3050 laptop GPU, run:
  ```powershell
  cloudflared tunnel --url http://127.0.0.1:8000
  ```
