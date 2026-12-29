# Stage 1: Build React 19 SPA
FROM node:22-alpine AS frontend-builder
WORKDIR /app/frontend
COPY frontend/package*.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

# Stage 2: FastAPI + PyTorch Inference Server (Local Docker + Hugging Face Spaces compatible)
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=7860 \
    HOME=/home/user \
    HF_HOME=/app/.cache/huggingface \
    HF_HUB_DISABLE_SYMLINKS_WARNING=1 \
    MPLCONFIGDIR=/tmp/matplotlib \
    VERILENS_DATA_DIR=/app/data \
    VERILENS_ARTIFACTS_DIR=/app/data/artifacts \
    VERILENS_DB_PATH=/app/data/verilens.db \
    VERILENS_PRELOAD_MODELS=false

WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 curl \
    && rm -rf /var/lib/apt/lists/*

# Create non-root UID 1000 user required by Hugging Face Spaces
RUN useradd -m -u 1000 user

COPY backend/requirements.txt ./backend/requirements.txt
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu \
    -r backend/requirements.txt

COPY --chown=user:user backend/ ./backend/
COPY --chown=user:user src/ ./src/
COPY --chown=user:user --from=frontend-builder /app/frontend/dist ./frontend/dist

RUN mkdir -p /app/data/artifacts /app/.cache/huggingface /tmp/matplotlib \
    && chown -R user:user /app /tmp/matplotlib

USER user
EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
  CMD curl -f "http://127.0.0.1:${PORT:-7860}/api/health" || exit 1

WORKDIR /app/backend
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
