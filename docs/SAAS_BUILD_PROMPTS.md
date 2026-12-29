# VeriLens AI — Detailed SaaS Build Prompts

This document records the complete 8-prompt engineering plan executed to upgrade `Anurag637/Deepfake-Detection` into a full-stack, multi-user SaaS deepfake forensics platform (**VeriLens AI**).

See the artifact copy or review each stage below:
1. **Prompt 1 — Cleanup, Environment & Pretrained ML Foundation:** Remove legacy v1 files, prepare `.venv` (PyTorch CUDA + FastAPI + PyAV) and `frontend/node_modules`, verify pretrained non-gated Hugging Face models (`CommunityForensics-DeepfakeDet-ViT`, `SigLIP-512`, `ViT-v2`, `Swin-SDXL`, `Wav2Vec2-v2`).
2. **Prompt 2 — SaaS Backend Auth, Workspaces, API Keys & Quotas:** Add `User`, `ApiKey`, `UsageEvent` ORM models, safe SQLite migration, `bcrypt` password hashing, signed HS256 JWT + HttpOnly cookies, `vl_live_...` API keys, monthly quota enforcement, `/api/auth/*`, `/api/keys/*`, `/api/analytics/overview`, and versioned `/api/v1/*` endpoints.
3. **Prompt 3 — Forensic Pipeline Hardening:** Scope analyses & usage events to user workspaces, verify multimodal inference + ELA/FFT/Noise/EXIF/C2PA + Gradient×Input saliency + PyAV audio/video + ReportLab PDF export.
4. **Prompt 4 — Public SaaS Marketing Website:** Build `LandingPage.tsx` with sticky navbar, hero, interactive pipeline showcase, capabilities bento grid, transparent model stack table, sandbox deployment tiers, tabbed API code preview, FAQ accordion, and footer.
5. **Prompt 5 — Auth UI & SaaS Console Shell:** Build `AuthPage.tsx` (login/signup + 1-click demo workspace) and upgrade `App.tsx` with hash/path routing, user profile card, quota bar, and theme toggle.
6. **Prompt 6 — SaaS Dashboard, Developer Portal & Billing/Usage:** Build `DashboardPage.tsx` (real Recharts time series + KPIs), `DevelopersPage.tsx` (API key CRUD + once-only reveal dialog + endpoint docs), and `BillingPage.tsx` (quota usage + sandbox plan switcher).
7. **Prompt 7 — Testing, Model Download & Browser Verification:** Run full `pytest`, `tsc`, `vite build`, real inference tests, and live visual QA in Chrome DevTools / browser subagent.
8. **Prompt 8 — Docker, CI/CD & Flagship README:** Verify packaging, scripts, `.gitignore`, CI workflow, and rewrite `README.md` with honest model provenance and live screenshots.
