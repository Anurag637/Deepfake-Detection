# Deploying VeriLens AI to Hugging Face Spaces (Free 24×7 Hosting)

Hugging Face Spaces **Docker SDK** provides **2 vCPU + 16 GB RAM free**, which fits our PyTorch multimodal ensemble (`CF-ViT`, `SigLIP-512`, `ViT-v2`, `Swin-SDXL`, `Wav2Vec2-v2`) comfortably.

## Step 1 — Create the Space
1. Open https://huggingface.co/new-space
2. Set:
   - **Space name:** `verilens-ai`
   - **License:** `mit`
   - **SDK:** **Docker** → **Blank**
   - **Hardware:** `CPU basic · 2 vCPU · 16 GB · FREE`
   - **Visibility:** Public (or Private)
3. Click **Create Space**.

## Step 2 — Add Optional Secret
In your Space → **Settings → Variables and secrets**:
- Add Secret `VERILENS_SECRET_KEY` = any long random string (e.g. 48+ chars) so JWT sessions remain stable across restarts.
- *(Optional)* Add Secret `HF_TOKEN` for faster unthrottled Hugging Face model downloads.

## Step 3 — Push This Repo to Your Space
Run the included PowerShell script (replaces the Space's README with the HF YAML frontmatter automatically and pushes cleanly):

```powershell
.\scripts\deploy_hf.ps1 -SpaceRepo "https://huggingface.co/spaces/<YOUR_HF_USERNAME>/verilens-ai"
```

Or manually:
```bash
git clone https://huggingface.co/spaces/<YOUR_HF_USERNAME>/verilens-ai hf-space
cp -r Dockerfile backend frontend src deploy/huggingface/README.md hf-space/
cd hf-space
git add .
git commit -m "Deploy VeriLens AI v2.0 to Hugging Face Spaces"
git push
```

## Step 4 — Done!
Once the Docker build finishes (~4–6 minutes), your live 24×7 URL will be:
`https://<YOUR_HF_USERNAME>-verilens-ai.hf.space`

- Interactive API docs: `https://<YOUR_HF_USERNAME>-verilens-ai.hf.space/docs`
- Health check: `https://<YOUR_HF_USERNAME>-verilens-ai.hf.space/api/health`

## Notes
- The container runs as non-root **UID `1000`** on **port `7860`**, with `HF_HOME=/app/.cache/huggingface` and `MPLCONFIGDIR=/tmp/matplotlib`.
- `VERILENS_PRELOAD_MODELS=false` keeps startup fast so the Spaces health check passes in seconds; models download automatically on first scan (or via **Models & Lab → Preload**).
- Note that free Spaces have ephemeral container disk; enable Persistent Storage if you want SQLite case history to survive restarts.
