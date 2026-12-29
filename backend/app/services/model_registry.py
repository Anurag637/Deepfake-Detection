from __future__ import annotations

import logging
import os
import threading
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from huggingface_hub import try_to_load_from_cache
from PIL import Image
from transformers import (
    AutoFeatureExtractor,
    AutoImageProcessor,
    AutoModelForAudioClassification,
    AutoModelForImageClassification,
)

from app.core.config import MODEL_SPECS, ModelSpec, settings
from app.schemas.analysis import ModelInfoResponse, ModelScore, SettingsPayload

logger = logging.getLogger(__name__)

# Reduce Windows symlink warning clutter from huggingface_hub
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


def resolve_device() -> tuple[torch.device, str | None, float | None]:
    requested = settings.device.lower().strip()
    cuda_ok = torch.cuda.is_available()
    if requested == "cuda" and cuda_ok:
        device = torch.device("cuda:0")
    elif requested == "auto" and cuda_ok:
        device = torch.device("cuda:0")
    else:
        device = torch.device("cpu")

    gpu_name: str | None = None
    gpu_mem_gb: float | None = None
    if cuda_ok:
        props = torch.cuda.get_device_properties(0)
        gpu_name = props.name
        gpu_mem_gb = round(props.total_memory / (1024**3), 2)
    return device, gpu_name, gpu_mem_gb


@dataclass
class LoadedModel:
    spec: ModelSpec
    processor: Any
    model: torch.nn.Module
    device: torch.device
    dtype: torch.dtype
    load_time_ms: int
    fake_index: int | None = None
    real_index: int | None = None


def _is_cached(hf_id: str) -> bool:
    for filename in ("model.safetensors", "pytorch_model.bin", "config.json"):
        if filename == "config.json":
            continue
        found = try_to_load_from_cache(repo_id=hf_id, filename=filename)
        if isinstance(found, str):
            return True
    return False


def _preprocess_community_forensics(image: Image.Image) -> torch.Tensor:
    """Exact CLIP-normalized 440->384 center crop specified by CommunityForensics card."""
    rgb = image.convert("RGB")
    w, h = rgb.size
    scale = 440.0 / max(1, min(w, h))
    new_w = max(384, int(round(w * scale)))
    new_h = max(384, int(round(h * scale)))
    resized = rgb.resize((new_w, new_h), Image.Resampling.BICUBIC)
    left = (new_w - 384) // 2
    top = (new_h - 384) // 2
    cropped = resized.crop((left, top, left + 384, top + 384))
    arr = np.asarray(cropped, dtype=np.float32) / 255.0
    mean = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
    std = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)
    arr = (arr - mean) / std
    return torch.from_numpy(arr.transpose(2, 0, 1))


def _resolve_label_indices(spec: ModelSpec, model: torch.nn.Module) -> tuple[int | None, int | None]:
    if spec.output_mode == "sigmoid_single":
        return 0, None
    id2label = getattr(model.config, "id2label", None) or {}
    normalized = {int(k): str(v).strip().lower() for k, v in id2label.items()}
    fake_idx = None
    real_idx = None
    for idx, label in normalized.items():
        if fake_idx is None and any(tok in label for tok in spec.fake_labels):
            fake_idx = idx
        if real_idx is None and any(tok in label for tok in spec.real_labels):
            real_idx = idx
    if fake_idx is None and real_idx is not None and len(normalized) == 2:
        fake_idx = 1 - real_idx
    if real_idx is None and fake_idx is not None and len(normalized) == 2:
        real_idx = 1 - fake_idx
    if fake_idx is None and len(normalized) == 2:
        logger.warning("Could not match fake label in %s (%s); defaulting idx=1", spec.key, normalized)
        fake_idx, real_idx = 1, 0
    return fake_idx, real_idx


class ModelRegistry:
    def __init__(self) -> None:
        self.device, self.gpu_name, self.gpu_memory_gb = resolve_device()
        self._loaded: dict[str, LoadedModel] = {}
        self._errors: dict[str, str] = {}
        self._lock = threading.Lock()
        self._model_locks: dict[str, threading.Lock] = {k: threading.Lock() for k in MODEL_SPECS}

    def list_loaded_keys(self) -> list[str]:
        with self._lock:
            return list(self._loaded.keys())

    def get_loaded(self, key: str) -> LoadedModel | None:
        with self._lock:
            return self._loaded.get(key)

    def ensure_loaded(self, key: str) -> LoadedModel:
        if key not in MODEL_SPECS:
            raise KeyError(f"Unknown model key: {key}")
        existing = self.get_loaded(key)
        if existing is not None:
            return existing

        with self._model_locks[key]:
            existing = self.get_loaded(key)
            if existing is not None:
                return existing

            spec = MODEL_SPECS[key]
            t0 = time.perf_counter()
            local_only = settings.offline_only
            dtype = (
                torch.float16
                if self.device.type == "cuda" and settings.use_fp16_on_cuda
                else torch.float32
            )
            logger.info("Loading model '%s' (%s) on %s [%s]...", key, spec.hf_id, self.device, dtype)

            try:
                if spec.modality == "image":
                    try:
                        processor = AutoImageProcessor.from_pretrained(
                            spec.hf_id, local_files_only=local_only
                        )
                    except Exception as proc_err:
                        if spec.key == "community_forensics_vit":
                            logger.warning(
                                "Using manual CLIP 440->384 processor for %s: %s", spec.key, proc_err
                            )
                            processor = None
                        else:
                            raise
                    model = AutoModelForImageClassification.from_pretrained(
                        spec.hf_id,
                        local_files_only=local_only,
                        low_cpu_mem_usage=True,
                    )
                    if spec.key == "community_forensics_vit":
                        # Verify corrected CVPR 2025 architecture metadata
                        assert getattr(model.config, "num_labels", None) == 1, (
                            "CommunityForensics config mismatch: expected num_labels=1"
                        )
                else:
                    processor = AutoFeatureExtractor.from_pretrained(
                        spec.hf_id, local_files_only=local_only
                    )
                    model = AutoModelForAudioClassification.from_pretrained(
                        spec.hf_id,
                        local_files_only=local_only,
                        low_cpu_mem_usage=True,
                    )
                    # Keep Wav2Vec2 in fp32 for numerical stability on raw waveforms
                    dtype = torch.float32

                model.eval()
                model.to(device=self.device, dtype=dtype)
                for p in model.parameters():
                    p.requires_grad_(False)

                fake_idx, real_idx = _resolve_label_indices(spec, model)
                load_ms = int((time.perf_counter() - t0) * 1000)

                entry = LoadedModel(
                    spec=spec,
                    processor=processor,
                    model=model,
                    device=self.device,
                    dtype=dtype,
                    load_time_ms=load_ms,
                    fake_index=fake_idx,
                    real_index=real_idx,
                )
                with self._lock:
                    self._loaded[key] = entry
                    self._errors.pop(key, None)
                logger.info(
                    "Loaded '%s' in %d ms (fake_idx=%s, real_idx=%s, id2label=%s)",
                    key,
                    load_ms,
                    fake_idx,
                    real_idx,
                    getattr(model.config, "id2label", None),
                )
                return entry
            except Exception as exc:
                msg = str(exc)
                with self._lock:
                    self._errors[key] = msg
                logger.exception("Failed loading model '%s': %s", key, msg)
                raise

    def unload(self, key: str) -> bool:
        with self._lock:
            removed = self._loaded.pop(key, None)
        if removed is not None:
            del removed.model
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            return True
        return False

    def describe_models(self, user_settings: SettingsPayload) -> list[ModelInfoResponse]:
        items: list[ModelInfoResponse] = []
        for key, spec in MODEL_SPECS.items():
            loaded = self.get_loaded(key)
            err = self._errors.get(key)
            items.append(
                ModelInfoResponse(
                    key=spec.key,
                    hf_id=spec.hf_id,
                    display_name=spec.display_name,
                    short_name=spec.short_name,
                    modality=spec.modality,
                    architecture=spec.architecture,
                    output_mode=spec.output_mode,
                    size_mb=spec.size_mb,
                    license=spec.license,
                    enabled=user_settings.enabled_models.get(key, spec.default_enabled),
                    weight=user_settings.model_weights.get(key, spec.default_weight),
                    loaded=loaded is not None,
                    cached_locally=(loaded is not None) or _is_cached(spec.hf_id),
                    device=str(loaded.device) if loaded else None,
                    load_time_ms=loaded.load_time_ms if loaded else None,
                    last_error=err,
                    specialty=spec.specialty,
                    description=spec.description,
                    caveat=spec.caveat,
                    source_url=spec.source_url,
                )
            )
        return items

    def _prepare_image_batch(self, entry: LoadedModel, images: list[Image.Image]) -> torch.Tensor:
        rgb_images = [img.convert("RGB") for img in images]
        if entry.spec.key == "community_forensics_vit" and entry.processor is None:
            return torch.stack([_preprocess_community_forensics(img) for img in rgb_images])
        inputs = entry.processor(images=rgb_images, return_tensors="pt")
        return inputs["pixel_values"]

    def _extract_probs(
        self, entry: LoadedModel, logits: torch.Tensor
    ) -> list[tuple[float, float, dict[str, float]]]:
        logits_f32 = logits.detach().float().cpu()
        results: list[tuple[float, float, dict[str, float]]] = []
        if entry.spec.output_mode == "sigmoid_single" or logits_f32.shape[-1] == 1:
            fake_probs = torch.sigmoid(logits_f32.view(-1)).tolist()
            for fp in fake_probs:
                fp_c = float(min(1.0, max(0.0, fp)))
                rp_c = 1.0 - fp_c
                results.append((fp_c, rp_c, {"Fake": round(fp_c, 5), "Real": round(rp_c, 5)}))
            return results

        probs = torch.softmax(logits_f32, dim=-1)
        id2label = getattr(entry.model.config, "id2label", None) or {}
        fake_idx = entry.fake_index if entry.fake_index is not None else 1
        real_idx = entry.real_index if entry.real_index is not None else (1 - fake_idx)
        for row in probs:
            row_list = row.tolist()
            fp = float(min(1.0, max(0.0, row_list[fake_idx])))
            rp = float(min(1.0, max(0.0, row_list[real_idx])))
            raw_map = {
                str(id2label.get(i, id2label.get(str(i), f"class_{i}"))): round(float(v), 5)
                for i, v in enumerate(row_list)
            }
            results.append((fp, rp, raw_map))
        return results

    def predict_images_batch(
        self,
        images: list[Image.Image],
        user_settings: SettingsPayload,
        model_keys: list[str] | None = None,
    ) -> list[list[ModelScore]]:
        if not images:
            return []
        if model_keys is None:
            model_keys = [
                k
                for k, spec in MODEL_SPECS.items()
                if spec.modality == "image"
                and user_settings.enabled_models.get(k, spec.default_enabled)
                and user_settings.model_weights.get(k, spec.default_weight) > 0
            ]
        if not model_keys:
            model_keys = ["community_forensics_vit"]

        per_image: list[list[ModelScore]] = [[] for _ in images]
        batch_size = 8 if self.device.type == "cuda" else 4

        for key in model_keys:
            spec = MODEL_SPECS[key]
            weight = float(user_settings.model_weights.get(key, spec.default_weight))
            if weight <= 0:
                weight = max(0.1, spec.default_weight)
            try:
                entry = self.ensure_loaded(key)
                t0 = time.perf_counter()
                all_probs: list[tuple[float, float, dict[str, float]]] = []
                for start in range(0, len(images), batch_size):
                    chunk = images[start : start + batch_size]
                    pixel_values = self._prepare_image_batch(entry, chunk).to(
                        device=entry.device, dtype=entry.dtype
                    )
                    with torch.inference_mode():
                        outputs = entry.model(pixel_values=pixel_values)
                    all_probs.extend(self._extract_probs(entry, outputs.logits))
                total_ms = int((time.perf_counter() - t0) * 1000)
                per_ms = max(1, total_ms // len(images))

                for idx, (fp, rp, raw_map) in enumerate(all_probs):
                    per_image[idx].append(
                        ModelScore(
                            model_key=spec.key,
                            hf_id=spec.hf_id,
                            display_name=spec.display_name,
                            short_name=spec.short_name,
                            architecture=spec.architecture,
                            modality="image",
                            weight=weight,
                            fake_probability=round(fp, 4),
                            real_probability=round(rp, 4),
                            predicted_label="Fake" if fp >= 0.5 else "Real",
                            latency_ms=per_ms,
                            device=str(entry.device),
                            raw_labels=raw_map,
                        )
                    )
            except Exception as exc:
                logger.warning("Skipping image model '%s' due to error: %s", key, exc)
                for idx in range(len(images)):
                    per_image[idx].append(
                        ModelScore(
                            model_key=spec.key,
                            hf_id=spec.hf_id,
                            display_name=spec.display_name,
                            short_name=spec.short_name,
                            architecture=spec.architecture,
                            modality="image",
                            weight=0.0,
                            fake_probability=0.5,
                            real_probability=0.5,
                            predicted_label="Error",
                            latency_ms=0,
                            device=str(self.device),
                            error=str(exc),
                        )
                    )
        return per_image

    def predict_image(
        self,
        image: Image.Image,
        user_settings: SettingsPayload,
        model_keys: list[str] | None = None,
    ) -> list[ModelScore]:
        return self.predict_images_batch([image], user_settings, model_keys=model_keys)[0]

    def predict_audio_segments(
        self,
        waveforms_16k: list[np.ndarray],
        user_settings: SettingsPayload,
        model_keys: list[str] | None = None,
    ) -> tuple[list[ModelScore], list[float]]:
        """Score a list of 16 kHz mono float32 segments. Returns (ensemble model scores, per-segment fake probs)."""
        if not waveforms_16k:
            return [], []
        if model_keys is None:
            model_keys = [
                k
                for k, spec in MODEL_SPECS.items()
                if spec.modality == "audio"
                and user_settings.enabled_models.get(k, spec.default_enabled)
                and user_settings.model_weights.get(k, spec.default_weight) > 0
            ]
        if not model_keys:
            model_keys = ["wav2vec2_audio_v2"]

        model_scores: list[ModelScore] = []
        weighted_seg_sum = np.zeros(len(waveforms_16k), dtype=np.float64)
        total_weight = 0.0

        for key in model_keys:
            spec = MODEL_SPECS[key]
            weight = float(user_settings.model_weights.get(key, spec.default_weight))
            if weight <= 0:
                weight = max(0.1, spec.default_weight)
            try:
                entry = self.ensure_loaded(key)
                t0 = time.perf_counter()
                seg_probs: list[float] = []
                seg_real_probs: list[float] = []
                raw_acc: dict[str, float] = {}

                for seg in waveforms_16k:
                    seg_clean = np.asarray(seg, dtype=np.float32)
                    if seg_clean.size < 1600:
                        seg_clean = np.pad(seg_clean, (0, 1600 - seg_clean.size))
                    proc_name = type(entry.processor).__name__
                    proc_kwargs: dict[str, Any] = {
                        "sampling_rate": 16000,
                        "return_tensors": "pt",
                    }
                    # ASTFeatureExtractor pads/truncates to fixed mel max_length internally
                    if "AST" not in proc_name:
                        proc_kwargs["padding"] = True
                    inputs = entry.processor(seg_clean, **proc_kwargs)
                    inputs = {k: v.to(device=entry.device, dtype=entry.dtype) for k, v in inputs.items()}
                    with torch.inference_mode():
                        logits = entry.model(**inputs).logits
                    fp, rp, raw_map = self._extract_probs(entry, logits)[0]
                    seg_probs.append(fp)
                    seg_real_probs.append(rp)
                    for rk, rv in raw_map.items():
                        raw_acc[rk] = raw_acc.get(rk, 0.0) + rv

                latency_ms = int((time.perf_counter() - t0) * 1000)
                avg_fp = float(np.mean(seg_probs))
                avg_rp = float(np.mean(seg_real_probs))
                avg_raw = {k: round(v / len(waveforms_16k), 5) for k, v in raw_acc.items()}

                weighted_seg_sum += np.array(seg_probs, dtype=np.float64) * weight
                total_weight += weight

                model_scores.append(
                    ModelScore(
                        model_key=spec.key,
                        hf_id=spec.hf_id,
                        display_name=spec.display_name,
                        short_name=spec.short_name,
                        architecture=spec.architecture,
                        modality="audio",
                        weight=weight,
                        fake_probability=round(avg_fp, 4),
                        real_probability=round(avg_rp, 4),
                        predicted_label="Fake" if avg_fp >= 0.5 else "Real",
                        latency_ms=latency_ms,
                        device=str(entry.device),
                        raw_labels=avg_raw,
                    )
                )
            except Exception as exc:
                logger.warning("Skipping audio model '%s' due to error: %s", key, exc)
                model_scores.append(
                    ModelScore(
                        model_key=spec.key,
                        hf_id=spec.hf_id,
                        display_name=spec.display_name,
                        short_name=spec.short_name,
                        architecture=spec.architecture,
                        modality="audio",
                        weight=0.0,
                        fake_probability=0.5,
                        real_probability=0.5,
                        predicted_label="Error",
                        latency_ms=0,
                        device=str(self.device),
                        error=str(exc),
                    )
                )

        if total_weight > 0:
            per_seg = [round(float(x), 4) for x in (weighted_seg_sum / total_weight)]
        else:
            per_seg = [0.5 for _ in waveforms_16k]
        return model_scores, per_seg


registry = ModelRegistry()
