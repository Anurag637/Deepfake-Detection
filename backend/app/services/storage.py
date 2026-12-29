from __future__ import annotations

import hashlib
import re
import shutil
from pathlib import Path

from app.core.config import settings

_SAFE_ID_RE = re.compile(r"^[a-f0-9]{16,64}$")
_SAFE_ARTIFACT_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,80}$")


def compute_sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def compute_sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def analysis_dir(analysis_id: str) -> Path:
    if not _SAFE_ID_RE.match(analysis_id):
        raise ValueError("Invalid analysis id")
    target = (settings.artifacts_dir / analysis_id).resolve()
    root = settings.artifacts_dir.resolve()
    if root not in target.parents:
        raise ValueError("Path escapes artifact root")
    target.mkdir(parents=True, exist_ok=True)
    return target


def artifact_path(analysis_id: str, filename: str) -> Path:
    if not _SAFE_ARTIFACT_RE.match(filename) or ".." in filename:
        raise ValueError("Invalid artifact name")
    base = analysis_dir(analysis_id)
    target = (base / filename).resolve()
    if target.parent != base:
        raise ValueError("Path escapes analysis directory")
    return target


def save_artifact_bytes(analysis_id: str, filename: str, data: bytes) -> str:
    path = artifact_path(analysis_id, filename)
    path.write_bytes(data)
    return filename


def artifact_url(analysis_id: str, filename: str | None) -> str | None:
    if not filename:
        return None
    return f"{settings.api_prefix}/media/{analysis_id}/{filename}"


def delete_analysis_artifacts(analysis_id: str) -> None:
    if not _SAFE_ID_RE.match(analysis_id):
        return
    target = (settings.artifacts_dir / analysis_id).resolve()
    root = settings.artifacts_dir.resolve()
    if root in target.parents and target.exists():
        shutil.rmtree(target, ignore_errors=True)
