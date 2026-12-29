from __future__ import annotations

import io
import logging

import cv2
import numpy as np
import torch
from PIL import Image

from app.services.model_registry import _preprocess_community_forensics, registry
from app.services.storage import save_artifact_bytes

logger = logging.getLogger(__name__)


def _blend_heatmap(image: Image.Image, norm_map: np.ndarray, alpha: float = 0.48) -> tuple[bytes, bytes]:
    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    h, w = rgb.shape[:2]
    max_side = 1024
    if max(h, w) > max_side:
        scale = max_side / max(h, w)
        rgb = cv2.resize(rgb, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        h, w = rgb.shape[:2]

    heat_resized = cv2.resize(norm_map.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    heat_resized = np.clip(heat_resized, 0.0, 1.0)
    heat_u8 = (heat_resized * 255.0).astype(np.uint8)
    heat_bgr = cv2.applyColorMap(heat_u8, cv2.COLORMAP_TURBO)
    heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)

    # Weight alpha by local saliency intensity so low-saliency background stays readable
    weight = (heat_resized[:, :, None] ** 0.85) * alpha
    blended = np.clip(rgb.astype(np.float32) * (1.0 - weight) + heat_rgb.astype(np.float32) * weight, 0, 255).astype(np.uint8)

    overlay_buf = io.BytesIO()
    Image.fromarray(blended).save(overlay_buf, format="PNG", optimize=True)
    raw_buf = io.BytesIO()
    Image.fromarray(heat_rgb).save(raw_buf, format="PNG", optimize=True)
    return overlay_buf.getvalue(), raw_buf.getvalue()


def generate_saliency_map(
    analysis_id: str,
    image: Image.Image,
    preferred_models: list[str] | None = None,
) -> tuple[str | None, str]:
    """Generate real Gradient × Input saliency overlay from a loaded ViT/SigLIP detector."""
    candidates = preferred_models or [
        "community_forensics_vit",
        "vit_deepfake_v2",
        "siglip_deepfake_v1",
        "swin_sdxl_detector",
    ]
    loaded_entry = None
    for key in candidates:
        candidate = registry.get_loaded(key)
        if candidate is not None:
            loaded_entry = candidate
            break

    if loaded_entry is not None:
        try:
            rgb = image.convert("RGB")
            if loaded_entry.spec.key == "community_forensics_vit" and loaded_entry.processor is None:
                pv = _preprocess_community_forensics(rgb).unsqueeze(0)
            else:
                pv = loaded_entry.processor(images=[rgb], return_tensors="pt")["pixel_values"]

            pv = pv.to(device=loaded_entry.device, dtype=loaded_entry.dtype).detach().clone()
            pv.requires_grad_(True)

            with torch.enable_grad():
                outputs = loaded_entry.model(pixel_values=pv)
                logits = outputs.logits
                if logits.shape[-1] == 1:
                    target = logits.view(-1)[0]
                else:
                    idx = loaded_entry.fake_index if loaded_entry.fake_index is not None else 1
                    target = logits[0, idx]
                loaded_entry.model.zero_grad(set_to_none=True)
                grads = torch.autograd.grad(target, pv, retain_graph=False, create_graph=False)[0]

            # SmoothGrad-lite / Gradient × Input magnitude across color channels
            sal = (grads.float() * pv.float()).abs().mean(dim=1).squeeze(0).detach().cpu().numpy()
            sal = cv2.GaussianBlur(sal, (0, 0), sigmaX=max(3.0, sal.shape[0] / 42.0))
            lo, hi = float(np.percentile(sal, 5)), float(np.percentile(sal, 99.5))
            norm_map = np.clip((sal - lo) / max(1e-6, hi - lo), 0.0, 1.0)

            overlay_bytes, _raw_bytes = _blend_heatmap(image, norm_map, alpha=0.62)
            filename = save_artifact_bytes(analysis_id, "heatmap.png", overlay_bytes)
            return filename, f"Gradient×Input Saliency ({loaded_entry.spec.short_name})"
        except Exception as exc:
            logger.warning("Gradient saliency failed on %s (%s); using texture-residual fallback", loaded_entry.spec.key, exc)

    # Honest fallback: local high-frequency + compression residual attention map
    try:
        arr = np.asarray(image.convert("RGB"), dtype=np.float32)
        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
        blurred = cv2.GaussianBlur(gray, (7, 7), 1.5)
        hf = np.abs(gray - blurred)
        hf = cv2.GaussianBlur(hf, (0, 0), sigmaX=max(4.0, min(gray.shape) / 48.0))
        lo, hi = float(np.percentile(hf, 5)), float(np.percentile(hf, 99.5))
        norm_map = np.clip((hf - lo) / max(1e-6, hi - lo), 0.0, 1.0)
        overlay_bytes, _ = _blend_heatmap(image, norm_map, alpha=0.55)
        filename = save_artifact_bytes(analysis_id, "heatmap.png", overlay_bytes)
        return filename, "High-Frequency Residual Map (fallback)"
    except Exception as exc:
        logger.warning("Fallback saliency failed: %s", exc)
        return None, "Unavailable"
