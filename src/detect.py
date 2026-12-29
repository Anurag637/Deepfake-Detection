"""CLI deepfake detector for images using the VeriLens pretrained ensemble."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.db.database import SessionLocal, init_db  # noqa: E402
from app.services.pipeline import run_image_analysis  # noqa: E402
from app.services.settings_service import get_settings_payload  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze an image with the VeriLens AI ensemble.")
    parser.add_argument("--input", type=Path, required=True, help="Path to image file.")
    parser.add_argument("--json", action="store_true", help="Print full JSON forensic report.")
    parser.add_argument("--save", action="store_true", help="Persist analysis to local SQLite history.")
    args = parser.parse_args()

    if not args.input.exists():
        raise FileNotFoundError(f"Input file not found: {args.input}")

    init_db()
    db = SessionLocal()
    try:
        cfg = get_settings_payload(db)
        data = args.input.read_bytes()
        res = run_image_analysis(
            db,
            raw_bytes=data,
            filename=args.input.name,
            mime_type="image/jpeg",
            user_settings=cfg,
            persist=args.save,
        )
    finally:
        db.close()

    if args.json:
        print(res.model_dump_json(indent=2))
        return

    print(f"\n=== VeriLens Image Forensic Report ===")
    print(f"File           : {res.filename} ({res.width}x{res.height})")
    print(f"SHA-256        : {res.sha256_hash}")
    print(f"Verdict        : {res.verdict} (Risk: {res.risk_level.upper()})")
    print(f"Authenticity   : {res.authenticity_score:.1f} / 100")
    print(f"Fake Prob      : {res.fake_probability * 100:.1f}%")
    print(f"Agreement      : {res.agreement_score * 100:.0f}%  |  Time: {res.processing_ms} ms")
    print("\nModel Breakdown:")
    for ms in res.model_scores:
        status = f"{ms.fake_probability * 100:5.1f}% fake" if not ms.error else f"ERR ({ms.error})"
        print(f"  - {ms.short_name:<12} | {status} | w={ms.weight:.2f} | {ms.latency_ms} ms")
    if res.faces:
        print(f"\nFaces Detected : {len(res.faces)} (peak {(res.face_score or 0) * 100:.1f}% fake)")
    if res.findings:
        print("\nFindings:")
        for f in res.findings:
            print(f"  [{f.severity.upper()}] {f.title}")


if __name__ == "__main__":
    main()
