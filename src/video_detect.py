"""CLI multimodal video + audio deepfake forensic analyzer."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.db.database import SessionLocal, init_db  # noqa: E402
from app.services.pipeline import run_video_analysis  # noqa: E402
from app.services.settings_service import get_settings_payload  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze a video (+ audio track) with VeriLens AI.")
    parser.add_argument("--input", type=Path, required=True, help="Path to video file.")
    parser.add_argument("--max-frames", type=int, default=24)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    if not args.input.exists():
        raise FileNotFoundError(f"Video file not found: {args.input}")

    init_db()
    db = SessionLocal()
    try:
        cfg = get_settings_payload(db).model_copy(update={"video_max_frames": args.max_frames})
        res = run_video_analysis(
            db,
            raw_bytes=args.input.read_bytes(),
            filename=args.input.name,
            mime_type="video/mp4",
            user_settings=cfg,
            progress_cb=lambda p, s: print(f"[{p:5.1f}%] {s}") if not args.json else None,
        )
    finally:
        db.close()

    if args.json:
        print(res.model_dump_json(indent=2))
        return

    print("\n=== VeriLens Video Forensic Report ===")
    print(f"File           : {res.filename} ({res.duration_sec:.1f}s)")
    print(f"Verdict        : {res.verdict} (Risk: {res.risk_level.upper()})")
    print(f"Authenticity   : {res.authenticity_score:.1f} / 100")
    print(f"Fake Prob      : {res.fake_probability * 100:.1f}%")
    if res.temporal:
        print(
            f"Temporal Stats : {res.temporal.frames_sampled} frames | "
            f"mean={res.temporal.mean_fake_prob * 100:.1f}% | p90={res.temporal.p90_fake_prob * 100:.1f}% | "
            f"peak={res.temporal.max_fake_prob * 100:.1f}% at {res.temporal.peak_timestamp_sec:.1f}s"
        )
    if res.audio_score is not None:
        print(f"Audio Spoof    : {res.audio_score * 100:.1f}% fake")


if __name__ == "__main__":
    main()
