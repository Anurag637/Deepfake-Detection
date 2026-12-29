from __future__ import annotations

import io
import math
import struct
import sys
import wave
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, PngImagePlugin

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import settings  # noqa: E402
from app.db.database import init_db  # noqa: E402
from app.main import app  # noqa: E402
from app.schemas.analysis import ModelScore, SettingsPayload  # noqa: E402
from app.services import pipeline  # noqa: E402
from app.services.audio_analyzer import decode_audio_pyav  # noqa: E402
from app.services.image_forensics import (  # noqa: E402
    analyze_image_forensics,
    compute_ela,
    compute_fft_spectrum,
    compute_noise_residual,
    extract_image_metadata,
)
from app.services.pdf_report import build_forensic_pdf  # noqa: E402
from app.services.storage import compute_sha256_bytes  # noqa: E402


def _make_sample_image_bytes(fmt: str = "JPEG") -> bytes:
    rng = np.random.default_rng(7)
    arr = rng.integers(40, 220, size=(256, 256, 3), dtype=np.uint8)
    arr[80:160, 80:160] = np.clip(arr[80:160, 80:160].astype(np.int32) + 30, 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format=fmt)
    return buf.getvalue()


def _make_sample_wav_bytes(duration_sec: float = 2.0, sr: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        frames = bytearray()
        for n in range(int(duration_sec * sr)):
            val = int(12000 * math.sin(2 * math.pi * 440.0 * n / sr))
            frames.extend(struct.pack("<h", val))
        wf.writeframes(bytes(frames))
    return buf.getvalue()


def _mock_image_scores() -> list[ModelScore]:
    return [
        ModelScore(
            model_key="community_forensics_vit",
            hf_id="buildborderless/CommunityForensics-DeepfakeDet-ViT",
            display_name="CommunityForensics ViT-Small (CVPR 2025)",
            short_name="CF-ViT",
            architecture="ViT-Small",
            modality="image",
            weight=0.5,
            fake_probability=0.82,
            real_probability=0.18,
            predicted_label="Fake",
            latency_ms=42,
            device="cpu",
            raw_labels={"Fake": 0.82, "Real": 0.18},
        ),
        ModelScore(
            model_key="siglip_deepfake_v1",
            hf_id="prithivMLmods/deepfake-detector-model-v1",
            display_name="SigLIP-512 Deepfake Detector v1",
            short_name="SigLIP-512",
            architecture="SigLIP",
            modality="image",
            weight=0.5,
            fake_probability=0.76,
            real_probability=0.24,
            predicted_label="Fake",
            latency_ms=65,
            device="cpu",
            raw_labels={"Fake": 0.76, "Real": 0.24},
        ),
    ]


@pytest.fixture(autouse=True)
def _isolated_storage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(settings, "artifacts_dir", tmp_path / "artifacts")
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    settings.artifacts_dir.mkdir(parents=True, exist_ok=True)
    init_db()


def test_ela_fft_noise_and_metadata():
    raw = _make_sample_image_bytes("PNG")
    img = Image.open(io.BytesIO(raw)).convert("RGB")

    ela_rgb, ela_stats = compute_ela(img)
    assert ela_rgb.shape == (256, 256, 3)
    assert ela_stats["ela_mean"] >= 0.0

    fft_rgb, fft_stats = compute_fft_spectrum(img)
    assert fft_rgb.shape == (512, 512, 3)
    assert 0.0 <= fft_stats["fft_periodic_peak_score"] <= 1.0

    noise_rgb, noise_stats = compute_noise_residual(img)
    assert noise_rgb.shape == (256, 256, 3)
    assert noise_stats["noise_variance"] >= 0.0

    meta = extract_image_metadata(raw, img, compute_sha256_bytes(raw))
    assert meta.width == 256 and meta.height == 256
    assert meta.sha256_hash == compute_sha256_bytes(raw)

    res = analyze_image_forensics("a" * 32, img, save_maps=True)
    assert set(res.artifacts.keys()) == {"ela", "fft", "noise"}
    assert len(res.indicators) >= 5


def test_ai_software_marker_detection():
    buf = io.BytesIO()
    pnginfo = PngImagePlugin.PngInfo()
    pnginfo.add_text("parameters", "Portrait generated with ComfyUI SDXL workflow")
    Image.new("RGB", (128, 128), (120, 140, 160)).save(buf, format="PNG", pnginfo=pnginfo)
    raw = buf.getvalue()
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    meta = extract_image_metadata(raw, img, compute_sha256_bytes(raw))
    assert "ComfyUI" in meta.ai_software_markers
    assert "SDXL" in meta.ai_software_markers


def test_pyav_audio_decode_roundtrip(tmp_path: Path):
    wav_path = tmp_path / "tone.wav"
    wav_path.write_bytes(_make_sample_wav_bytes(1.5, 16000))
    waveform, orig_sr, channels, dur, codec = decode_audio_pyav(wav_path)
    assert orig_sr == 16000
    assert channels == 1
    assert 1.3 <= dur <= 1.7
    assert waveform.size > 16000
    assert codec is not None


def test_health_models_and_settings_api():
    with TestClient(app) as client:
        r = client.get("/api/health")
        assert r.status_code == 200
        assert r.json()["status"] == "ok"
        assert r.json()["ffmpeg_via_pyav"] is True

        m = client.get("/api/models")
        assert m.status_code == 200
        keys = {x["key"] for x in m.json()}
        assert "community_forensics_vit" in keys
        assert "wav2vec2_audio_v2" in keys

        s = client.get("/api/settings")
        assert s.status_code == 200
        payload = s.json()
        payload["fake_threshold"] = 0.62
        payload["suspicious_threshold"] = 0.38
        upd = client.put("/api/settings", json=payload)
        assert upd.status_code == 200
        assert upd.json()["fake_threshold"] == 0.62
        assert client.post("/api/settings/reset").status_code == 200


def test_upload_validation_and_traversal_defense():
    with TestClient(app) as client:
        assert client.post(
            "/api/analyze/image",
            files={"file": ("malware.exe", b"MZ123", "application/octet-stream")},
        ).status_code == 400
        assert client.post(
            "/api/analyze/image",
            files={"file": ("empty.jpg", b"", "image/jpeg")},
        ).status_code == 400
        assert client.get("/api/media/invalidid/secret.jpg").status_code in (400, 404)
        assert client.get("/api/media/..%2f..%2fetc/passwd").status_code in (400, 404)
        assert client.get("/api/nonexistent").status_code == 404


def test_saas_auth_apikeys_v1_analytics_and_plan_switch(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(pipeline.registry, "predict_image", lambda *_a, **_k: _mock_image_scores())
    monkeypatch.setattr(pipeline, "generate_saliency_map", lambda _aid, _img: (None, "Test saliency"))

    import uuid

    unique_email = f"qa_{uuid.uuid4().hex[:8]}@verilens.test"
    with TestClient(app) as client:
        # Unauthenticated /auth/me fails 401
        assert client.get("/api/auth/me").status_code == 401
        assert client.get("/api/v1/history").status_code == 401

        # Register
        reg = client.post(
            "/api/auth/register",
            json={"email": unique_email, "full_name": "QA Analyst", "password": "StrongPassword123!"},
        )
        assert reg.status_code == 201
        token = reg.json()["access_token"]
        assert reg.json()["user"]["plan"] == "free"
        assert reg.json()["user"]["monthly_scan_quota"] == 50

        # Duplicate email rejected
        dup = client.post(
            "/api/auth/register",
            json={"email": unique_email, "full_name": "Dup", "password": "StrongPassword123!"},
        )
        assert dup.status_code == 409

        # Wrong password rejected
        assert client.post(
            "/api/auth/login",
            json={"email": unique_email, "password": "wrong"},
        ).status_code == 401

        # Create API key
        jwt_headers = {"Authorization": f"Bearer {token}"}
        created = client.post("/api/keys", json={"name": "CI Bot"}, headers=jwt_headers)
        assert created.status_code == 201
        secret = created.json()["secret_key"]
        key_id = created.json()["id"]
        assert secret.startswith("vl_live_")

        # Authenticate public /api/v1/analyze/image with API key
        api_headers = {"Authorization": f"Bearer {secret}"}
        raw = _make_sample_image_bytes("JPEG")
        v1_res = client.post(
            "/api/v1/analyze/image",
            files={"file": ("api_suspect.jpg", raw, "image/jpeg")},
            headers=api_headers,
        )
        assert v1_res.status_code == 200
        aid = v1_res.json()["id"]
        assert v1_res.json()["verdict"] == "Likely Manipulated"

        # History via API key returns the item
        v1_hist = client.get("/api/v1/history", headers=api_headers)
        assert v1_hist.status_code == 200
        assert any(i["id"] == aid for i in v1_hist.json()["items"])

        # Analytics overview counts the scan + active API key
        ov = client.get("/api/analytics/overview?days=7", headers=jwt_headers)
        assert ov.status_code == 200
        ov_body = ov.json()
        assert ov_body["total_scans"] >= 1
        assert ov_body["scans_this_month"] >= 1
        assert ov_body["active_api_keys"] == 1
        assert len(ov_body["daily_volume"]) == 7

        # Switch plan tier (sandbox)
        pl = client.post("/api/auth/plan", json={"plan": "pro"}, headers=jwt_headers)
        assert pl.status_code == 200
        assert pl.json()["monthly_scan_quota"] == 1000

        # PDF export + JSON export + cleanup delete
        pdf = client.get(f"/api/history/{aid}/report.pdf", headers=jwt_headers)
        assert pdf.status_code == 200 and pdf.content[:4] == b"%PDF"

        js = client.get(f"/api/history/{aid}/report.json", headers=jwt_headers)
        assert js.status_code == 200 and js.json()["id"] == aid

        # Revoke API key → immediately 401
        rev = client.delete(f"/api/keys/{key_id}", headers=jwt_headers)
        assert rev.status_code == 200
        assert client.get("/api/v1/history", headers=api_headers).status_code == 401

        assert client.delete(f"/api/history/{aid}", headers=jwt_headers).status_code == 200


def test_pdf_generator_direct():
    from app.db.database import SessionLocal

    raw = _make_sample_image_bytes("JPEG")
    db = SessionLocal()
    try:
        orig = pipeline.registry.predict_image
        pipeline.registry.predict_image = lambda *_a, **_k: _mock_image_scores()
        try:
            analysis = pipeline.run_image_analysis(
                db, raw, "real_test.jpg", "image/jpeg", SettingsPayload(), persist=False
            )
        finally:
            pipeline.registry.predict_image = orig
    finally:
        db.close()

    pdf_bytes = build_forensic_pdf(analysis)
    assert pdf_bytes.startswith(b"%PDF")
    assert len(pdf_bytes) > 1500


def test_security_headers_magic_bytes_auth_mode_and_rate_limit(monkeypatch: pytest.MonkeyPatch):
    from app.core.rate_limit import rate_limiter

    rate_limiter.reset()
    with TestClient(app) as client:
        # 1. Security headers present
        r = client.get("/api/health")
        assert r.headers.get("x-content-type-options") == "nosniff"
        assert r.headers.get("x-frame-options") == "DENY"
        assert r.headers.get("referrer-policy") == "same-origin"

        # 2. Auth responses disable caching
        r_me = client.get("/api/auth/me")
        assert r_me.status_code == 401
        assert r_me.headers.get("cache-control") == "no-store"

        # 3. Spoofed non-image bytes with .jpg extension rejected
        spoof = client.post(
            "/api/analyze/image",
            files={"file": ("spoof.jpg", b"not actually an image payload", "image/jpeg")},
        )
        assert spoof.status_code == 400

        # 4. VERILENS_REQUIRE_AUTH=true locks down mutating & history routes
        monkeypatch.setattr(settings, "require_auth", True)
        assert client.put("/api/settings", json={}).status_code == 401
        assert client.post("/api/models/community_forensics_vit/unload").status_code == 401
        assert client.get("/api/history").status_code == 401
        monkeypatch.setattr(settings, "require_auth", False)

        # 5. Rate limiter returns 429 with Retry-After header
        monkeypatch.setattr(settings, "rate_limit_auth_per_min", 2)
        rate_limiter.reset()
        assert client.post("/api/auth/login", json={"email": "a@b.com", "password": "x"}).status_code == 401
        assert client.post("/api/auth/login", json={"email": "a@b.com", "password": "x"}).status_code == 401
        limited = client.post("/api/auth/login", json={"email": "a@b.com", "password": "x"})
        assert limited.status_code == 429
        assert "retry-after" in limited.headers
        rate_limiter.reset()


def test_enterprise_upgrades_fusion_watermark_timeline_and_audio_ensemble():
    from app.core.config import MODEL_SPECS
    from app.schemas.analysis import FrameScore
    from app.services.image_forensics import detect_corner_watermark_hint
    from app.services.video_analyzer import render_temporal_chart_png

    # 3-model diverse audio ensemble enabled by default (AST-ASVspoof5 + XLSR-53 + Wav2Vec2-v2)
    assert MODEL_SPECS["ast_asvspoof5"].default_enabled is True
    assert MODEL_SPECS["wav2vec2_xlsr_deepfake"].default_enabled is True
    assert MODEL_SPECS["wav2vec2_audio_v2"].default_enabled is True

    # Single-model confidence cap (never 99% from a lone model)
    _v, _r, conf_one = pipeline._classify_verdict(0.0, 1.0, SettingsPayload(), model_count=1)
    assert conf_one <= 0.84

    # Corner watermark heuristic detects bright compact bottom-right mark on dark background
    arr = np.full((320, 320, 3), 25, dtype=np.uint8)
    arr[296:308, 296:308] = 248
    wm_score, wm_corner = detect_corner_watermark_hint(Image.fromarray(arr))
    assert wm_score >= 0.35
    assert wm_corner == "bottom-right"

    # Temporal chart PNG renderer outputs valid PNG bytes
    frames = [
        FrameScore(frame_index=0, timestamp_sec=0.0, fake_probability=0.22, face_detected=True, face_count=1, face_fake_probability=0.28),
        FrameScore(frame_index=10, timestamp_sec=1.0, fake_probability=0.64, face_detected=True, face_count=2, face_fake_probability=0.76),
        FrameScore(frame_index=20, timestamp_sec=2.0, fake_probability=0.58, face_detected=True, face_count=2, face_fake_probability=0.69),
    ]
    chart_png = render_temporal_chart_png(frames)
    assert chart_png[:8] == b"\x89PNG\r\n\x1a\n"
    assert len(chart_png) > 10_000
