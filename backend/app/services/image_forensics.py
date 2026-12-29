from __future__ import annotations

import io
import math
import re
from typing import Any

import cv2
import numpy as np
from PIL import ExifTags, Image
from scipy.stats import kurtosis

from app.schemas.analysis import ImageForensicsResult, MetadataReport, SignalIndicator
from app.services.storage import save_artifact_bytes

AI_SOFTWARE_PATTERNS = [
    ("midjourney", "Midjourney"),
    ("stable diffusion", "Stable Diffusion"),
    ("stablediffusion", "Stable Diffusion"),
    ("automatic1111", "AUTOMATIC1111"),
    ("comfyui", "ComfyUI"),
    ("invokeai", "InvokeAI"),
    ("dall-e", "DALL-E"),
    ("dalle", "DALL-E"),
    ("adobe firefly", "Adobe Firefly"),
    ("firefly", "Adobe Firefly"),
    ("flux", "FLUX"),
    ("sdxl", "SDXL"),
    ("novelai", "NovelAI"),
    ("leonardo.ai", "Leonardo AI"),
    ("ideogram", "Ideogram"),
    ("imagen", "Imagen"),
    ("nano banana", "Nano Banana"),
    ("runway", "Runway"),
    ("sora", "Sora"),
    ("kling", "Kling"),
    ("pika", "Pika"),
    ("luma", "Luma"),
    ("dreamstudio", "DreamStudio"),
    ("civitai", "Civitai"),
    ("faceswap", "FaceSwap"),
    ("deepfacelab", "DeepFaceLab"),
    ("roop", "Roop"),
]


def _encode_png(rgb_or_gray: np.ndarray) -> bytes:
    if rgb_or_gray.ndim == 2:
        img = Image.fromarray(rgb_or_gray.astype(np.uint8), mode="L")
    else:
        img = Image.fromarray(rgb_or_gray.astype(np.uint8), mode="RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def _resize_for_artifact(arr: np.ndarray, max_side: int = 1024) -> np.ndarray:
    h, w = arr.shape[:2]
    m = max(h, w)
    if m <= max_side:
        return arr
    scale = max_side / m
    return cv2.resize(arr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)


def compute_ela(rgb_img: Image.Image, quality: int = 90) -> tuple[np.ndarray, dict[str, float]]:
    rgb = rgb_img.convert("RGB")
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    recompressed = Image.open(buf).convert("RGB")

    orig_arr = np.asarray(rgb, dtype=np.float32)
    comp_arr = np.asarray(recompressed, dtype=np.float32)
    diff = np.abs(orig_arr - comp_arr)
    gray_diff = np.mean(diff, axis=2)

    mean_err = float(np.mean(gray_diff))
    std_err = float(np.std(gray_diff))
    max_err = float(np.max(gray_diff))
    p95 = float(np.percentile(gray_diff, 95))
    hotspot_thresh = max(mean_err + 3.0 * std_err, 12.0)
    hotspot_ratio = float(np.mean(gray_diff > hotspot_thresh))

    # Scale for human-readable visualization using percentile stretch so low-error images remain interpretable
    scale_denom = max(p95 * 1.4, 8.0)
    norm = np.clip((gray_diff / scale_denom) * 255.0, 0, 255).astype(np.uint8)
    colored_bgr = cv2.applyColorMap(norm, cv2.COLORMAP_INFERNO)
    colored_rgb = cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)
    return colored_rgb, {
        "ela_mean": round(mean_err, 3),
        "ela_std": round(std_err, 3),
        "ela_max": round(max_err, 3),
        "ela_hotspot_ratio": round(hotspot_ratio, 4),
    }


def compute_fft_spectrum(rgb_img: Image.Image) -> tuple[np.ndarray, dict[str, float]]:
    gray = np.asarray(rgb_img.convert("L"), dtype=np.float32)
    # Standardize FFT size for comparable radial metrics
    target = 512
    resized = cv2.resize(gray, (target, target), interpolation=cv2.INTER_AREA)
    window = np.outer(np.hanning(target), np.hanning(target)).astype(np.float32)
    f = np.fft.fft2(resized * window)
    fshift = np.fft.fftshift(f)
    mag = np.log1p(np.abs(fshift))

    cy, cx = target // 2, target // 2
    yy, xx = np.ogrid[:target, :target]
    radius = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    max_r = target // 2

    # High-frequency energy ratio (outer 50% vs total excluding DC)
    valid = radius > 3
    high_mask = radius >= (max_r * 0.5)
    energy = np.abs(fshift) ** 2
    hf_ratio = float(np.sum(energy[high_mask]) / max(1e-6, np.sum(energy[valid])))

    # Radial power profile slope in log-log space
    r_int = np.clip(radius.astype(np.int32), 0, max_r - 1)
    radial_sum = np.bincount(r_int.ravel(), weights=mag.ravel(), minlength=max_r)
    radial_cnt = np.maximum(1, np.bincount(r_int.ravel(), minlength=max_r))
    radial_profile = radial_sum / radial_cnt
    fit_r = np.arange(8, int(max_r * 0.85), dtype=np.float64)
    fit_p = radial_profile[8 : int(max_r * 0.85)]
    slope = float(np.polyfit(np.log(fit_r), fit_p, 1)[0]) if fit_r.size > 4 else -1.5

    # Detect periodic grid/checkerboard spikes above smooth radial expectation (mid-high freqs)
    expected = radial_profile[np.clip(r_int, 0, max_r - 1)]
    residual = mag - expected
    mid_high = (radius >= 24) & (radius <= max_r * 0.92)
    res_vals = residual[mid_high]
    z_scores = (res_vals - float(np.mean(res_vals))) / max(1e-6, float(np.std(res_vals)))
    peak_score = float(np.clip(np.mean(z_scores > 4.5) * 400.0, 0.0, 1.0))

    # Render crisp colormap spectrum
    mag_norm = np.clip(
        (mag - float(np.percentile(mag, 5)))
        / max(1e-5, float(np.percentile(mag, 99.8)) - float(np.percentile(mag, 5)))
        * 255.0,
        0,
        255,
    ).astype(np.uint8)
    vis_bgr = cv2.applyColorMap(mag_norm, cv2.COLORMAP_TURBO)
    vis_rgb = cv2.cvtColor(vis_bgr, cv2.COLOR_BGR2RGB)
    return vis_rgb, {
        "fft_high_freq_ratio": round(hf_ratio, 5),
        "fft_radial_slope": round(slope, 3),
        "fft_periodic_peak_score": round(peak_score, 4),
    }


def compute_noise_residual(rgb_img: Image.Image) -> tuple[np.ndarray, dict[str, float]]:
    arr = np.asarray(rgb_img.convert("RGB"), dtype=np.float32)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)

    # High-pass noise residual: original minus Gaussian smoothed estimate
    blurred = cv2.GaussianBlur(gray, (5, 5), 1.0)
    residual = gray - blurred
    noise_var = float(np.var(residual))
    flat_res = residual.ravel()
    if flat_res.size > 100000:
        flat_res = flat_res[::4]
    noise_kurt = float(np.clip(kurtosis(flat_res, fisher=True, nan_policy="omit"), -5.0, 50.0))

    # Patch-wise variance dispersion (large inconsistency can signal local splicing/inpainting)
    h, w = residual.shape
    grid = 8
    ph, pw = max(8, h // grid), max(8, w // grid)
    patch_stds: list[float] = []
    for r in range(0, h - ph + 1, ph):
        for c in range(0, w - pw + 1, pw):
            patch_stds.append(float(np.std(residual[r : r + ph, c : c + pw])))
    if len(patch_stds) >= 4:
        med = max(1e-3, float(np.median(patch_stds)))
        uniformity = float(np.clip(np.std(patch_stds) / med, 0.0, 3.0))
    else:
        uniformity = 0.0

    # Sharpness & RGB inter-channel correlation
    lap = cv2.Laplacian(gray, cv2.CV_32F)
    sharpness = float(np.var(lap))

    r_ch = arr[:, :, 0].ravel()[::8]
    g_ch = arr[:, :, 1].ravel()[::8]
    b_ch = arr[:, :, 2].ravel()[::8]
    if np.std(r_ch) > 1e-4 and np.std(g_ch) > 1e-4 and np.std(b_ch) > 1e-4:
        c_rg = float(np.corrcoef(r_ch, g_ch)[0, 1])
        c_gb = float(np.corrcoef(g_ch, b_ch)[0, 1])
        c_rb = float(np.corrcoef(r_ch, b_ch)[0, 1])
        channel_corr = float(np.mean([c_rg, c_gb, c_rb]))
    else:
        channel_corr = 1.0

    # Visualize amplified absolute noise map with VIRIDIS
    abs_res = np.abs(residual)
    p98 = max(float(np.percentile(abs_res, 98)), 4.0)
    vis_norm = np.clip((abs_res / p98) * 255.0, 0, 255).astype(np.uint8)
    vis_bgr = cv2.applyColorMap(vis_norm, cv2.COLORMAP_MAGMA)
    vis_rgb = cv2.cvtColor(vis_bgr, cv2.COLOR_BGR2RGB)
    return vis_rgb, {
        "noise_variance": round(noise_var, 3),
        "noise_kurtosis": round(noise_kurt, 3),
        "noise_uniformity_score": round(uniformity, 3),
        "sharpness_laplacian": round(sharpness, 2),
        "color_channel_corr": round(channel_corr, 4),
    }


def extract_image_metadata(
    raw_bytes: bytes, rgb_img: Image.Image, sha256_hash: str
) -> MetadataReport:
    w, h = rgb_img.size
    g = math.gcd(w, h) if w > 0 and h > 0 else 1
    aspect = f"{w // g}:{h // g}" if w > 0 and h > 0 else None

    exif_tags: dict[str, str] = {}
    camera_make = None
    camera_model = None
    software = None
    dt_orig = None
    text_blobs: list[str] = []

    try:
        with Image.open(io.BytesIO(raw_bytes)) as raw_im:
            fmt = raw_im.format
            mode = raw_im.mode
            # PNG text chunks (ComfyUI, A1111, etc. embed generation prompts here!)
            for k, v in (raw_im.info or {}).items():
                if k.lower() in {"icc_profile", "exif", "xmp"}:
                    if isinstance(v, (bytes, bytearray)):
                        text_blobs.append(v[:16384].decode("latin-1", errors="ignore"))
                    continue
                val_str = str(v)[:300]
                exif_tags[f"info:{k}"] = val_str
                text_blobs.append(f"{k} {val_str}")
            exif = raw_im.getexif()
            if exif:
                for tag_id, value in exif.items():
                    tag_name = str(ExifTags.TAGS.get(tag_id, tag_id))
                    val_str = str(value)[:240]
                    if tag_name in {"MakerNote", "UserComment"} and len(val_str) > 120:
                        val_str = val_str[:120] + "…"
                    exif_tags[tag_name] = val_str
                    text_blobs.append(f"{tag_name} {val_str}")
                    if tag_name == "Make":
                        camera_make = val_str
                    elif tag_name == "Model":
                        camera_model = val_str
                    elif tag_name == "Software":
                        software = val_str
                    elif tag_name in {"DateTimeOriginal", "DateTime"} and dt_orig is None:
                        dt_orig = val_str
    except Exception:
        fmt = rgb_img.format
        mode = rgb_img.mode

    # Scan header/footer bytes for C2PA/JUMBF and AI generator markers (bounded for speed)
    scan_bytes = raw_bytes[:131072] + (raw_bytes[-65536:] if len(raw_bytes) > 131072 else b"")
    scan_lower = scan_bytes.lower()
    has_c2pa = bool(b"c2pa" in scan_lower or b"jumb" in scan_lower and b"contentauth" in scan_lower)

    combined_text = " ".join(text_blobs).lower() + " " + scan_lower.decode("latin-1", errors="ignore")
    markers: list[str] = []
    seen = set()
    for token, display in AI_SOFTWARE_PATTERNS:
        if token in combined_text and display not in seen:
            # Avoid false positive on generic word "flux" inside random binary bytes
            if token in {"flux", "sora", "pika", "luma", "roop"}:
                if not re.search(rf"(?<![a-z]){re.escape(token)}(?![a-z])", combined_text):
                    continue
            seen.add(display)
            markers.append(display)

    return MetadataReport(
        format=fmt,
        mode=mode,
        width=w,
        height=h,
        aspect_ratio=aspect,
        file_size_bytes=len(raw_bytes),
        sha256_hash=sha256_hash,
        has_exif=any(not k.startswith("info:") for k in exif_tags),
        camera_make=camera_make,
        camera_model=camera_model,
        software=software,
        datetime_original=dt_orig,
        has_c2pa_hint=has_c2pa,
        ai_software_markers=markers,
        exif_tags=dict(list(exif_tags.items())[:40]),
    )


def detect_corner_watermark_hint(rgb_img: Image.Image) -> tuple[float, str | None]:
    """Advisory heuristic checking four corners for isolated bright small overlay marks.

    Catches visible AI-generator sparkle/logo marks as a weak hint only; never claims
    cryptographic provenance or invisible SynthID detection.
    """
    gray = np.asarray(rgb_img.convert("L"), dtype=np.float32)
    h, w = gray.shape[:2]
    if min(h, w) < 160:
        return 0.0, None
    ch = max(24, int(h * 0.13))
    cw = max(24, int(w * 0.13))
    corners = {
        "top-left": gray[:ch, :cw],
        "top-right": gray[:ch, w - cw :],
        "bottom-left": gray[h - ch :, :cw],
        "bottom-right": gray[h - ch :, w - cw :],
    }
    best_score = 0.0
    best_corner: str | None = None
    for name, patch in corners.items():
        bg_med = float(np.median(patch))
        bright = patch > max(bg_med + 52.0, 200.0)
        frac = float(np.mean(bright))
        # A small compact badge/sparkle occupies roughly 0.4%–18% of a corner tile
        if 0.004 <= frac <= 0.18:
            edges = cv2.Canny(patch.astype(np.uint8), 80, 180)
            edge_frac = float(np.mean(edges > 0))
            if edge_frac >= 0.02:
                # Slight boost for bottom-right where generator watermarks most commonly sit
                corner_bias = 1.15 if name == "bottom-right" else 1.0
                score = float(np.clip((frac * 6.5 + edge_frac * 3.0) * corner_bias, 0.0, 1.0))
                if score > best_score:
                    best_score = score
                    best_corner = name
    return round(best_score, 3), best_corner


def analyze_image_forensics(
    analysis_id: str, rgb_img: Image.Image, save_maps: bool = True
) -> ImageForensicsResult:
    ela_rgb, ela_stats = compute_ela(rgb_img)
    fft_rgb, fft_stats = compute_fft_spectrum(rgb_img)
    noise_rgb, noise_stats = compute_noise_residual(rgb_img)
    wm_score, wm_corner = detect_corner_watermark_hint(rgb_img)

    artifacts: dict[str, str] = {}
    if save_maps:
        artifacts["ela"] = save_artifact_bytes(
            analysis_id, "ela.png", _encode_png(_resize_for_artifact(ela_rgb))
        )
        artifacts["fft"] = save_artifact_bytes(
            analysis_id, "fft.png", _encode_png(_resize_for_artifact(fft_rgb))
        )
        artifacts["noise"] = save_artifact_bytes(
            analysis_id, "noise.png", _encode_png(_resize_for_artifact(noise_rgb))
        )

    # Calibrated classical anomaly indicators (kept conservative — heuristic only, never overrules neural ensemble)
    ela_risk = float(np.clip((ela_stats["ela_hotspot_ratio"] - 0.015) / 0.06, 0.0, 1.0))
    fft_risk = float(np.clip(fft_stats["fft_periodic_peak_score"] * 1.1, 0.0, 1.0))
    noise_unif_risk = float(np.clip((noise_stats["noise_uniformity_score"] - 0.55) / 1.2, 0.0, 1.0))
    ultra_smooth_risk = 1.0 if noise_stats["noise_variance"] < 1.2 else (
        float(np.clip((4.0 - noise_stats["noise_variance"]) / 2.8, 0.0, 1.0))
        if noise_stats["noise_variance"] < 4.0
        else 0.0
    )

    heuristic_risk = round(
        float(np.clip(0.32 * ela_risk + 0.30 * fft_risk + 0.22 * noise_unif_risk + 0.16 * ultra_smooth_risk, 0.0, 1.0)),
        4,
    )

    def _status(r: float) -> str:
        if r >= 0.65:
            return "anomalous"
        if r >= 0.35:
            return "elevated"
        return "normal"

    indicators = [
        SignalIndicator(
            name="Error Level Hotspots",
            category="Compression",
            value=round(ela_stats["ela_hotspot_ratio"] * 100.0, 2),
            normalized_risk=round(ela_risk, 3),
            unit="%",
            status=_status(ela_risk),
            interpretation=(
                "High localized JPEG error spikes can indicate compositing or edits."
                if ela_risk >= 0.35
                else "Compression error residuals appear relatively uniform."
            ),
        ),
        SignalIndicator(
            name="FFT Periodic Artifacts",
            category="Frequency",
            value=round(fft_stats["fft_periodic_peak_score"] * 100.0, 1),
            normalized_risk=round(fft_risk, 3),
            unit="idx",
            status=_status(fft_risk),
            interpretation=(
                "Detected abnormal periodic peaks in the 2D frequency spectrum (common in upsamplers)."
                if fft_risk >= 0.35
                else "No strong periodic upsampling grid spikes detected."
            ),
        ),
        SignalIndicator(
            name="High-Freq Energy Ratio",
            category="Frequency",
            value=round(fft_stats["fft_high_freq_ratio"] * 100.0, 3),
            normalized_risk=round(float(np.clip(abs(fft_stats["fft_radial_slope"] + 1.4) / 1.5, 0.0, 1.0)), 3),
            unit="%",
            status="info",
            interpretation=f"Radial log-power slope: {fft_stats['fft_radial_slope']:.2f}.",
        ),
        SignalIndicator(
            name="Noise Variance Consistency",
            category="Sensor Noise",
            value=round(noise_stats["noise_uniformity_score"], 2),
            normalized_risk=round(noise_unif_risk, 3),
            unit="CV",
            status=_status(noise_unif_risk),
            interpretation=(
                "Noticeable noise mismatch across image blocks; check for spliced regions."
                if noise_unif_risk >= 0.35
                else "High-pass residual noise is consistent across image regions."
            ),
        ),
        SignalIndicator(
            name="Noise Floor Smoothness",
            category="Sensor Noise",
            value=round(noise_stats["noise_variance"], 2),
            normalized_risk=round(ultra_smooth_risk, 3),
            unit="var",
            status=_status(ultra_smooth_risk),
            interpretation=(
                "Unusually low residual sensor noise (typical of denoised or synthetic imagery)."
                if ultra_smooth_risk >= 0.35
                else "Natural micro-texture / sensor grain present."
            ),
        ),
        SignalIndicator(
            name="Laplacian Sharpness",
            category="Optics",
            value=round(noise_stats["sharpness_laplacian"], 1),
            normalized_risk=0.0,
            unit="var",
            status="info",
            interpretation="Measures focus energy; very low values reduce neural detector certainty.",
        ),
        SignalIndicator(
            name="Corner Overlay / Watermark Hint",
            category="Provenance",
            value=round(wm_score * 100.0, 1),
            normalized_risk=round(wm_score * 0.5, 3),
            unit="idx",
            status="elevated" if wm_score >= 0.55 and wm_corner == "bottom-right" else "info",
            interpretation=(
                f"Small high-contrast mark detected near {wm_corner}; inspect visually for an AI-generator logo/sparkle."
                if wm_corner and wm_score >= 0.45
                else "No isolated bright corner watermark pattern detected (advisory check only)."
            ),
        ),
    ]

    return ImageForensicsResult(
        **ela_stats,
        **fft_stats,
        **noise_stats,
        heuristic_risk=heuristic_risk,
        indicators=indicators,
        artifacts=artifacts,
    )
