from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from huggingface_hub import hf_hub_download
from PIL import Image

logger = logging.getLogger(__name__)

_YUNET_REPO = "opencv/face_detection_yunet"
_YUNET_FILE = "face_detection_yunet_2023mar.onnx"


@dataclass
class DetectedFace:
    bbox: tuple[int, int, int, int]  # x, y, w, h
    detector: str
    crop: Image.Image


class FaceDetector:
    """YuNet CNN face detector (OpenCV FaceDetectorYN) with Haar cascade fallback (OpenCV 4.x)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._yunet_path: Path | None = None
        self._yunet = None
        self._yunet_attempted = False

        self._frontal = None
        self._alt2 = None
        self._profile = None
        if hasattr(cv2, "CascadeClassifier"):
            base = Path(cv2.data.haarcascades)
            self._frontal = cv2.CascadeClassifier(str(base / "haarcascade_frontalface_default.xml"))
            self._alt2 = cv2.CascadeClassifier(str(base / "haarcascade_frontalface_alt2.xml"))
            self._profile = cv2.CascadeClassifier(str(base / "haarcascade_profileface.xml"))

    def _ensure_yunet(self):
        if self._yunet is not None or self._yunet_attempted:
            return self._yunet
        if not hasattr(cv2, "FaceDetectorYN"):
            self._yunet_attempted = True
            return None
        with self._lock:
            if self._yunet is not None or self._yunet_attempted:
                return self._yunet
            self._yunet_attempted = True
            try:
                model_path = hf_hub_download(repo_id=_YUNET_REPO, filename=_YUNET_FILE)
                self._yunet_path = Path(model_path)
                self._yunet = cv2.FaceDetectorYN.create(
                    str(self._yunet_path),
                    "",
                    (320, 320),
                    score_threshold=0.62,
                    nms_threshold=0.35,
                    top_k=5000,
                )
                logger.info("Loaded YuNet CNN face detector from %s", self._yunet_path.name)
            except Exception as exc:
                logger.warning("YuNet face detector unavailable (%s); using fallback", exc)
                self._yunet = None
        return self._yunet

    @staticmethod
    def _iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
        ax, ay, aw, ah = a
        bx, by, bw, bh = b
        x1 = max(ax, bx)
        y1 = max(ay, by)
        x2 = min(ax + aw, bx + bw)
        y2 = min(ay + ah, by + bh)
        inter = max(0, x2 - x1) * max(0, y2 - y1)
        if inter == 0:
            return 0.0
        union = aw * ah + bw * bh - inter
        return inter / max(1, union)

    def _nms(
        self, boxes: list[tuple[tuple[int, int, int, int], str]], iou_thresh: float = 0.35
    ) -> list[tuple[tuple[int, int, int, int], str]]:
        ordered = sorted(boxes, key=lambda item: item[0][2] * item[0][3], reverse=True)
        kept: list[tuple[tuple[int, int, int, int], str]] = []
        for box, det in ordered:
            if all(self._iou(box, prev_box) < iou_thresh for prev_box, _ in kept):
                kept.append((box, det))
        return kept

    def _detect_yunet(
        self, rgb: np.ndarray, min_size_px: int
    ) -> list[tuple[tuple[int, int, int, int], str]]:
        det = self._ensure_yunet()
        if det is None:
            return []
        h, w = rgb.shape[:2]
        scale = 1.0
        max_dim = max(w, h)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        if max_dim > 1024:
            scale = 1024.0 / max_dim
            bgr_in = cv2.resize(bgr, (max(1, int(w * scale)), max(1, int(h * scale))))
        else:
            bgr_in = bgr
        ih, iw = bgr_in.shape[:2]
        with self._lock:
            det.setInputSize((iw, ih))
            _ok, faces = det.detect(bgr_in)
        if faces is None or len(faces) == 0:
            return []
        out: list[tuple[tuple[int, int, int, int], str]] = []
        for row in faces:
            x, y, bw, bh = row[:4]
            ox = max(0, int(round(x / scale)))
            oy = max(0, int(round(y / scale)))
            ow = max(1, min(w - ox, int(round(bw / scale))))
            oh = max(1, min(h - oy, int(round(bh / scale))))
            if min(ow, oh) >= min_size_px:
                out.append(((ox, oy, ow, oh), "YuNet-CNN"))
        return out

    def _detect_haar(
        self, rgb: np.ndarray, min_size_px: int
    ) -> list[tuple[tuple[int, int, int, int], str]]:
        if self._frontal is None:
            return []
        h, w = rgb.shape[:2]
        gray = cv2.equalizeHist(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
        scale = 1.0
        if max(w, h) > 1280:
            scale = 1280.0 / max(w, h)
            gray_small = cv2.resize(gray, (int(w * scale), int(h * scale)))
        else:
            gray_small = gray
        min_dim = max(min_size_px, int(min(gray_small.shape[:2]) * 0.06))
        candidates: list[tuple[tuple[int, int, int, int], str]] = []
        for clf, name, neigh in (
            (self._frontal, "Haar-Frontal", 5),
            (self._alt2, "Haar-Alt2", 4),
            (self._profile, "Haar-Profile", 5),
        ):
            if candidates or clf is None or clf.empty():
                continue
            hits = clf.detectMultiScale(
                gray_small, scaleFactor=1.1, minNeighbors=neigh, minSize=(min_dim, min_dim)
            )
            for (x, y, bw, bh) in hits:
                candidates.append(
                    ((int(x / scale), int(y / scale), int(bw / scale), int(bh / scale)), name)
                )
        return candidates

    def detect(
        self,
        image: Image.Image,
        max_faces: int = 6,
        margin_ratio: float = 0.28,
        min_size_px: int = 36,
    ) -> list[DetectedFace]:
        rgb = np.asarray(image.convert("RGB"))
        h, w = rgb.shape[:2]
        if h < min_size_px or w < min_size_px:
            return []

        candidates = self._detect_yunet(rgb, min_size_px)
        if not candidates:
            candidates = self._detect_haar(rgb, min_size_px)

        kept = self._nms(candidates)[:max_faces]
        results: list[DetectedFace] = []
        pil_rgb = image.convert("RGB")
        for (x, y, bw, bh), det_name in kept:
            cx = x + bw / 2.0
            cy = y + bh / 2.0
            side = max(bw, bh) * (1.0 + 2.0 * margin_ratio)
            x1 = max(0, int(round(cx - side / 2.0)))
            y1 = max(0, int(round(cy - side / 2.0)))
            x2 = min(w, int(round(cx + side / 2.0)))
            y2 = min(h, int(round(cy + side / 2.0)))
            crop = pil_rgb.crop((x1, y1, max(x1 + 1, x2), max(y1 + 1, y2)))
            results.append(DetectedFace(bbox=(x, y, bw, bh), detector=det_name, crop=crop))
        return results


def draw_face_annotations(
    image: Image.Image, faces: list[tuple[tuple[int, int, int, int], float | None]]
) -> Image.Image:
    rgb = np.asarray(image.convert("RGB")).copy()
    thickness = max(2, min(rgb.shape[:2]) // 220)
    font_scale = max(0.45, min(rgb.shape[:2]) / 900.0)
    for idx, ((x, y, w, h), prob) in enumerate(faces):
        if prob is None:
            color = (56, 189, 248)
            label = f"Face #{idx + 1}"
        elif prob >= 0.55:
            color = (239, 68, 68)
            label = f"Face #{idx + 1}: {prob * 100:.0f}% Fake"
        elif prob >= 0.35:
            color = (245, 158, 11)
            label = f"Face #{idx + 1}: {prob * 100:.0f}% Suspicious"
        else:
            color = (16, 185, 129)
            label = f"Face #{idx + 1}: {(1 - prob) * 100:.0f}% Real"

        cv2.rectangle(rgb, (x, y), (x + w, y + h), color, thickness)
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)
        ty1 = max(0, y - th - baseline - 8)
        cv2.rectangle(rgb, (x, ty1), (x + tw + 12, ty1 + th + baseline + 8), color, -1)
        cv2.putText(
            rgb,
            label,
            (x + 6, ty1 + th + 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (15, 23, 42),
            max(1, thickness - 1),
            cv2.LINE_AA,
        )
    return Image.fromarray(rgb)


face_detector = FaceDetector()
