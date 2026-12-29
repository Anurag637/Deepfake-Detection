"""Real-time OpenCV webcam deepfake monitor HUD using VeriLens pretrained models."""

from __future__ import annotations

import argparse
import sys
import time
from collections import deque
from pathlib import Path

import cv2
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.services.face_detector import face_detector  # noqa: E402
from app.services.model_registry import registry  # noqa: E402
from app.services.settings_service import default_settings_payload  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Real-time webcam deepfake detector HUD.")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--interval", type=float, default=0.6, help="Seconds between neural inference ticks.")
    parser.add_argument("--model", type=str, default="community_forensics_vit")
    args = parser.parse_args()

    cfg = default_settings_payload()
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam index {args.camera}")

    print(f"Warming up '{args.model}' on {registry.device}... Press 'q' to quit.")
    registry.ensure_loaded(args.model)

    last_infer = 0.0
    history: deque[float] = deque(maxlen=40)
    last_prob = 0.0
    last_boxes: list[tuple[tuple[int, int, int, int], float]] = []

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            now = time.perf_counter()
            if now - last_infer >= args.interval:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                pil = Image.fromarray(rgb)
                faces = face_detector.detect(pil, max_faces=3)
                boxes_out: list[tuple[tuple[int, int, int, int], float]] = []
                if faces:
                    for df in faces:
                        sc = registry.predict_image(df.crop, cfg, model_keys=[args.model])
                        fp = sc[0].fake_probability if sc and not sc[0].error else 0.5
                        boxes_out.append((df.bbox, fp))
                    last_prob = max(p for _, p in boxes_out)
                else:
                    sc = registry.predict_image(pil, cfg, model_keys=[args.model])
                    last_prob = sc[0].fake_probability if sc and not sc[0].error else 0.5
                last_boxes = boxes_out
                history.append(last_prob)
                last_infer = now

            for (x, y, w, h), fp in last_boxes:
                color = (68, 68, 239) if fp >= 0.55 else ((11, 158, 245) if fp >= 0.35 else (129, 185, 16))
                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                label = f"{'FAKE' if fp >= 0.55 else 'REAL'} {fp * 100:.0f}%"
                cv2.putText(frame, label, (x, max(20, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            verdict_color = (68, 68, 239) if last_prob >= 0.55 else ((11, 158, 245) if last_prob >= 0.35 else (129, 185, 16))
            cv2.rectangle(frame, (12, 12), (285, 78), (15, 23, 42), -1)
            cv2.putText(frame, "VERILENS LIVE", (24, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (226, 232, 240), 1)
            cv2.putText(
                frame,
                f"Fake Prob: {last_prob * 100:.1f}%",
                (24, 64),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                verdict_color,
                2,
            )
            cv2.imshow("VeriLens AI — Live Deepfake Monitor (Press q to quit)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
