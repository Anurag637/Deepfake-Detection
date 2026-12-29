from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

from app.api import (
    routes_analytics,
    routes_analyze,
    routes_apikeys,
    routes_auth,
    routes_history,
    routes_models,
    routes_settings,
    routes_v1,
)
from app.core.config import MODEL_SPECS, settings
from app.core.logging import configure_logging
from app.db.database import init_db
from app.services.model_registry import registry

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    configure_logging(settings.debug)
    settings.ensure_dirs()
    Image.MAX_IMAGE_PIXELS = settings.max_image_pixels
    init_db()
    logger.info(
        "%s v%s ready | device=%s | gpu=%s",
        settings.app_name,
        settings.app_version,
        registry.device,
        registry.gpu_name or "none",
    )
    if settings.preload_models:
        for key, spec in MODEL_SPECS.items():
            if spec.default_enabled:
                try:
                    registry.ensure_loaded(key)
                except Exception as exc:
                    logger.warning("Preload skipped for %s: %s", key, exc)
    yield


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="Multimodal Deepfake & Synthetic Media Forensics API (Image, Video, Audio, Live Webcam).",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def security_headers_middleware(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "same-origin"
    response.headers["Permissions-Policy"] = "camera=(self), microphone=(), geolocation=()"
    if request.url.path.startswith("/api/auth") or request.url.path.startswith("/api/keys"):
        response.headers["Cache-Control"] = "no-store"
    return response

app.include_router(routes_auth.router, prefix=settings.api_prefix)
app.include_router(routes_apikeys.router, prefix=settings.api_prefix)
app.include_router(routes_analytics.router, prefix=settings.api_prefix)
app.include_router(routes_models.router, prefix=settings.api_prefix)
app.include_router(routes_analyze.router, prefix=settings.api_prefix)
app.include_router(routes_history.router, prefix=settings.api_prefix)
app.include_router(routes_settings.router, prefix=settings.api_prefix)
app.include_router(routes_v1.router, prefix=settings.api_prefix)

# Serve built React SPA when present (production single-server mode)
dist_dir = settings.frontend_dist_dir
if dist_dir.exists() and (dist_dir / "index.html").exists():
    assets_dir = dist_dir / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    def serve_spa(full_path: str):
        if full_path.startswith("api/") or full_path == "api":
            from fastapi import HTTPException

            raise HTTPException(status_code=404, detail="API endpoint not found.")
        candidate = (dist_dir / full_path).resolve()
        if full_path and dist_dir.resolve() in candidate.parents and candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(dist_dir / "index.html")
