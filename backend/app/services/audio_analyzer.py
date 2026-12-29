from __future__ import annotations

import io
import logging
from pathlib import Path
from typing import Callable

import av
import matplotlib
import numpy as np
from scipy import signal

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from app.schemas.analysis import (
    AudioForensicsResult,
    AudioSegmentScore,
    ModelScore,
    SettingsPayload,
    SignalIndicator,
)
from app.services.model_registry import registry
from app.services.storage import save_artifact_bytes

logger = logging.getLogger(__name__)

TARGET_SR = 16000


def decode_audio_pyav(file_path: Path, max_duration_sec: float = 120.0) -> tuple[np.ndarray, int, int, float, str | None]:
    """Decode audio (or video's audio stream) to 16 kHz mono float32 using PyAV."""
    container = av.open(str(file_path))
    try:
        if not container.streams.audio:
            raise ValueError("No audio stream found in media file.")
        stream = container.streams.audio[0]
        cctx = stream.codec_context
        orig_sr = int(getattr(cctx, "sample_rate", None) or getattr(cctx, "rate", None) or 16000)
        channels = int(getattr(cctx, "channels", None) or 1)
        codec_name = cctx.name if cctx else None

        resampler = av.audio.resampler.AudioResampler(
            format="fltp", layout="mono", rate=TARGET_SR
        )
        chunks: list[np.ndarray] = []
        total_samples = 0
        max_samples = int(TARGET_SR * max_duration_sec)

        for frame in container.decode(stream):
            resampled_frames = resampler.resample(frame)
            if not isinstance(resampled_frames, list):
                resampled_frames = [resampled_frames]
            for rf in resampled_frames:
                arr = rf.to_ndarray()
                if arr.ndim > 1:
                    arr = np.mean(arr, axis=0)
                chunks.append(arr.astype(np.float32, copy=False))
                total_samples += arr.size
                if total_samples >= max_samples:
                    break
            if total_samples >= max_samples:
                break

        if not chunks:
            raise ValueError("Decoded audio stream is empty.")

        waveform = np.concatenate(chunks)[:max_samples]
        duration_sec = float(waveform.size / TARGET_SR)
        # Normalize extreme clipping safely while preserving relative loudness stats
        return waveform, orig_sr, channels, duration_sec, codec_name
    finally:
        container.close()


def _compute_mel_spectrogram(waveform: np.ndarray, sr: int = TARGET_SR, n_fft: int = 1024, hop: int = 256, n_mels: int = 80) -> np.ndarray:
    if waveform.size < n_fft:
        waveform = np.pad(waveform, (0, n_fft - waveform.size))
    _freqs, _times, zxx = signal.stft(waveform, fs=sr, nperseg=n_fft, noverlap=n_fft - hop, window="hann")
    power = (np.abs(zxx) ** 2).astype(np.float32)

    # Build triangular mel filterbank
    def hz_to_mel(hz: float) -> float:
        return 2595.0 * np.log10(1.0 + hz / 700.0)

    def mel_to_hz(mel: np.ndarray) -> np.ndarray:
        return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

    mels = np.linspace(hz_to_mel(20.0), hz_to_mel(sr / 2.0), n_mels + 2)
    hz_pts = mel_to_hz(mels)
    bins = np.floor((n_fft + 1) * hz_pts / sr).astype(np.int32)
    bins = np.clip(bins, 0, power.shape[0] - 1)
    fb = np.zeros((n_mels, power.shape[0]), dtype=np.float32)
    for m in range(1, n_mels + 1):
        left, center, right = bins[m - 1], bins[m], bins[m + 1]
        if center > left:
            fb[m - 1, left:center] = (np.arange(left, center) - left) / (center - left)
        if right > center:
            fb[m - 1, center:right] = (right - np.arange(center, right)) / (right - center)
    mel_spec = fb @ power
    mel_db = 10.0 * np.log10(np.maximum(mel_spec, 1e-10))
    return mel_db


def _render_spectrogram_png(mel_db: np.ndarray, duration_sec: float, sr: int = TARGET_SR) -> bytes:
    fig, ax = plt.subplots(figsize=(9, 3.2), dpi=130)
    fig.patch.set_facecolor("#0b1120")
    ax.set_facecolor("#0b1120")
    vmax = float(np.percentile(mel_db, 99.5))
    vmin = max(vmax - 75.0, float(np.percentile(mel_db, 5)))
    n_mels = mel_db.shape[0]
    im = ax.imshow(
        mel_db,
        origin="lower",
        aspect="auto",
        cmap="magma",
        vmin=vmin,
        vmax=vmax,
        extent=[0.0, max(0.1, duration_sec), 0.0, float(n_mels)],
    )
    # Place y-ticks at true mel-warped positions so Hz labels match actual frequencies
    mel_min = 2595.0 * np.log10(1.0 + 20.0 / 700.0)
    mel_max = 2595.0 * np.log10(1.0 + (sr / 2.0) / 700.0)
    tick_hz = [100, 250, 500, 1000, 2000, 4000, 8000]
    tick_hz = [h for h in tick_hz if h <= sr / 2.0]
    tick_pos = [
        ((2595.0 * np.log10(1.0 + h / 700.0) - mel_min) / (mel_max - mel_min)) * n_mels
        for h in tick_hz
    ]
    ax.set_yticks(tick_pos)
    ax.set_yticklabels([f"{h}" if h < 1000 else f"{h // 1000}k" for h in tick_hz])
    ax.set_xlabel("Time (seconds)", color="#94a3b8", fontsize=9)
    ax.set_ylabel("Frequency (Hz, Mel scale)", color="#94a3b8", fontsize=9)
    ax.set_title("Log-Mel Spectrogram (16 kHz Mono)", color="#e2e8f0", fontsize=10, pad=8)
    ax.tick_params(colors="#64748b", labelsize=8)
    for spine in ax.spines.values():
        spine.set_color("#1e293b")
    cbar = fig.colorbar(im, ax=ax, pad=0.02, format="%.0f dB")
    cbar.ax.tick_params(colors="#64748b", labelsize=7)
    cbar.outline.set_edgecolor("#1e293b")
    fig.tight_layout(pad=1.0)
    buf = io.BytesIO()
    fig.savefig(buf, format="PNG", facecolor=fig.get_facecolor())
    plt.close(fig)
    return buf.getvalue()


def _render_waveform_png(waveform: np.ndarray, duration_sec: float, segments: list[AudioSegmentScore]) -> bytes:
    fig, ax = plt.subplots(figsize=(9, 2.5), dpi=130)
    fig.patch.set_facecolor("#0b1120")
    ax.set_facecolor("#0f172a")

    max_pts = 2400
    if waveform.size > max_pts:
        step = waveform.size // max_pts
        trimmed = waveform[: step * max_pts].reshape(max_pts, step)
        mins = trimmed.min(axis=1)
        maxs = trimmed.max(axis=1)
        t = np.linspace(0.0, max(0.1, duration_sec), max_pts)
        ax.fill_between(t, mins, maxs, color="#38bdf8", alpha=0.85, linewidth=0)
    else:
        t = np.linspace(0.0, max(0.1, duration_sec), max(1, waveform.size))
        ax.plot(t, waveform, color="#38bdf8", linewidth=0.8)

    # Shade segments with elevated fake probability
    for seg in segments:
        if seg.fake_probability >= 0.55:
            ax.axvspan(seg.start_sec, seg.end_sec, color="#ef4444", alpha=0.18)
        elif seg.fake_probability >= 0.35:
            ax.axvspan(seg.start_sec, seg.end_sec, color="#f59e0b", alpha=0.14)

    ax.set_xlim(0.0, max(0.1, duration_sec))
    ax.set_ylim(-1.05, 1.05)
    ax.set_xlabel("Time (seconds)", color="#94a3b8", fontsize=9)
    ax.set_ylabel("Amplitude", color="#94a3b8", fontsize=9)
    ax.set_title("Waveform & Spoof Risk Regions", color="#e2e8f0", fontsize=10, pad=8)
    ax.tick_params(colors="#64748b", labelsize=8)
    ax.grid(axis="x", color="#1e293b", linestyle="--", linewidth=0.6)
    for spine in ax.spines.values():
        spine.set_color("#1e293b")
    fig.tight_layout(pad=1.0)
    buf = io.BytesIO()
    fig.savefig(buf, format="PNG", facecolor=fig.get_facecolor())
    plt.close(fig)
    return buf.getvalue()


def _compute_acoustic_features(waveform: np.ndarray, sr: int = TARGET_SR) -> dict[str, float]:
    w = np.asarray(waveform, dtype=np.float32)
    peak = float(np.max(np.abs(w))) if w.size else 0.0
    clipping_ratio = float(np.mean(np.abs(w) >= 0.99)) if w.size else 0.0

    # Frame RMS & silence ratio
    frame_len = 512
    hop = 256
    if w.size < frame_len:
        w = np.pad(w, (0, frame_len - w.size))
    frames = np.lib.stride_tricks.sliding_window_view(w, frame_len)[::hop]
    rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
    rms_mean = float(np.mean(rms))
    rms_std = float(np.std(rms))
    silence_ratio = float(np.mean(rms < max(0.004, rms_mean * 0.12)))

    # Zero-crossing rate
    zcr = float(np.mean(np.abs(np.diff(np.signbit(w).astype(np.int8)))))

    # Spectrum stats
    freqs, psd = signal.welch(w, fs=sr, nperseg=min(1024, max(256, w.size // 4)))
    mag = np.sqrt(np.maximum(psd, 1e-16))
    mag_sum = float(np.sum(mag)) + 1e-12
    centroid = float(np.sum(freqs * mag) / mag_sum)
    cumsum = np.cumsum(psd)
    rolloff_idx = int(np.searchsorted(cumsum, 0.85 * cumsum[-1])) if cumsum.size else 0
    rolloff = float(freqs[min(rolloff_idx, freqs.size - 1)]) if freqs.size else 0.0
    flatness = float(np.exp(np.mean(np.log(np.maximum(psd, 1e-16)))) / (np.mean(psd) + 1e-16))

    hf_mask = freqs >= 4000.0
    hf_energy_ratio = float(np.sum(psd[hf_mask]) / (np.sum(psd) + 1e-12))

    # Effective bandwidth cutoff (highest frequency carrying >0.5% of peak PSD)
    psd_max = float(np.max(psd)) if psd.size else 0.0
    active_freqs = freqs[psd >= psd_max * 0.001] if psd_max > 0 else np.array([0.0])
    cutoff_hz = float(active_freqs[-1]) if active_freqs.size else 0.0

    return {
        "rms_mean": round(rms_mean, 5),
        "rms_std": round(rms_std, 5),
        "silence_ratio": round(silence_ratio, 4),
        "spectral_centroid_hz": round(centroid, 1),
        "spectral_rolloff_hz": round(rolloff, 1),
        "spectral_flatness": round(flatness, 5),
        "high_freq_energy_ratio": round(hf_energy_ratio, 5),
        "zero_crossing_rate": round(zcr, 5),
        "clipping_ratio": round(clipping_ratio, 5),
        "bandwidth_cutoff_hz": round(cutoff_hz, 1),
        "peak": peak,
    }


def _slice_segments(
    waveform: np.ndarray, sr: int = TARGET_SR, window_sec: float = 4.0, max_segments: int = 12
) -> tuple[list[np.ndarray], list[tuple[float, float, float, bool]]]:
    win = int(sr * window_sec)
    total = waveform.size
    if total <= win:
        rms_db = float(20.0 * np.log10(max(1e-6, np.sqrt(np.mean(waveform ** 2)))))
        return [waveform], [(0.0, round(total / sr, 2), round(rms_db, 1), rms_db < -48.0)]

    max_start = total - win
    num_seg = min(max_segments, max(2, int(np.ceil(total / (sr * 3.0)))))
    starts = np.linspace(0, max_start, num_seg).astype(int)
    waves: list[np.ndarray] = []
    meta: list[tuple[float, float, float, bool]] = []
    for st in starts:
        seg = waveform[st : st + win]
        rms_db = float(20.0 * np.log10(max(1e-6, np.sqrt(np.mean(seg ** 2)))))
        waves.append(seg)
        meta.append((round(st / sr, 2), round((st + win) / sr, 2), round(rms_db, 1), rms_db < -48.0))
    return waves, meta


def analyze_audio_file(
    analysis_id: str,
    file_path: Path,
    user_settings: SettingsPayload,
    progress_cb: Callable[[float, str], None] | None = None,
    save_visuals: bool = True,
) -> tuple[AudioForensicsResult, list[ModelScore]]:
    if progress_cb:
        progress_cb(15.0, "Decoding audio stream to 16 kHz mono...")
    waveform, orig_sr, channels, duration_sec, codec = decode_audio_pyav(file_path)

    if progress_cb:
        progress_cb(35.0, "Computing spectral & acoustic forensics...")
    acoustic = _compute_acoustic_features(waveform, TARGET_SR)
    waves, seg_meta = _slice_segments(waveform, TARGET_SR, window_sec=4.0, max_segments=12)

    if progress_cb:
        progress_cb(55.0, f"Scoring {len(waves)} audio window(s) with Wav2Vec2...")
    model_scores, per_seg_probs = registry.predict_audio_segments(waves, user_settings)

    segments = [
        AudioSegmentScore(
            segment_index=i,
            start_sec=st,
            end_sec=en,
            fake_probability=per_seg_probs[i] if i < len(per_seg_probs) else 0.5,
            rms_db=rms_db,
            is_silent=is_silent,
        )
        for i, (st, en, rms_db, is_silent) in enumerate(seg_meta)
    ]

    artifacts: dict[str, str] = {}
    if save_visuals:
        if progress_cb:
            progress_cb(82.0, "Rendering mel-spectrogram & waveform visualizations...")
        mel_db = _compute_mel_spectrogram(waveform[: TARGET_SR * 45], TARGET_SR)
        spec_bytes = _render_spectrogram_png(mel_db, min(duration_sec, 45.0))
        wave_bytes = _render_waveform_png(waveform, duration_sec, segments)
        artifacts["spectrogram"] = save_artifact_bytes(analysis_id, "spectrogram.png", spec_bytes)
        artifacts["waveform"] = save_artifact_bytes(analysis_id, "waveform.png", wave_bytes)

    # Conservative acoustic heuristic signals
    bw_risk = 0.65 if acoustic["bandwidth_cutoff_hz"] < 5500 else (0.25 if acoustic["bandwidth_cutoff_hz"] < 6800 else 0.0)
    flat_risk = float(np.clip((acoustic["spectral_flatness"] - 0.12) / 0.25, 0.0, 1.0))
    silence_risk = 0.35 if acoustic["silence_ratio"] > 0.55 else 0.0
    heuristic_risk = round(float(np.clip(0.5 * bw_risk + 0.3 * flat_risk + 0.2 * silence_risk, 0.0, 1.0)), 4)

    indicators = [
        SignalIndicator(
            name="Effective Bandwidth Cutoff",
            category="Spectral",
            value=acoustic["bandwidth_cutoff_hz"],
            normalized_risk=round(bw_risk, 3),
            unit="Hz",
            status="elevated" if bw_risk >= 0.35 else "normal",
            interpretation=(
                "Narrow frequency cutoff detected; may indicate low-bitrate vocoder or heavy codec compression."
                if bw_risk >= 0.35
                else "Full speech-band spectral content preserved."
            ),
        ),
        SignalIndicator(
            name="Spectral Flatness",
            category="Spectral",
            value=round(acoustic["spectral_flatness"], 4),
            normalized_risk=round(flat_risk, 3),
            unit="ratio",
            status="elevated" if flat_risk >= 0.45 else "normal",
            interpretation=(
                "Elevated noise-like flatness across frequencies."
                if flat_risk >= 0.45
                else "Harmonic tonal structure consistent with speech."
            ),
        ),
        SignalIndicator(
            name="High-Frequency Energy (>4 kHz)",
            category="Spectral",
            value=round(acoustic["high_freq_energy_ratio"] * 100.0, 2),
            normalized_risk=0.0,
            unit="%",
            status="info",
            interpretation="Neural TTS vocoders sometimes under- or over-generate upper harmonics.",
        ),
        SignalIndicator(
            name="Silence Ratio",
            category="Prosody",
            value=round(acoustic["silence_ratio"] * 100.0, 1),
            normalized_risk=round(silence_risk, 3),
            unit="%",
            status="elevated" if silence_risk > 0.2 else "normal",
            interpretation=(
                "High proportion of silence/pauses; verify active speech segments."
                if silence_risk > 0.2
                else "Active speech cadence detected."
            ),
        ),
        SignalIndicator(
            name="Spectral Centroid",
            category="Timbre",
            value=acoustic["spectral_centroid_hz"],
            normalized_risk=0.0,
            unit="Hz",
            status="info",
            interpretation="Center of mass of the audio frequency spectrum.",
        ),
        SignalIndicator(
            name="Clipping Ratio",
            category="Integrity",
            value=round(acoustic["clipping_ratio"] * 100.0, 3),
            normalized_risk=min(1.0, acoustic["clipping_ratio"] * 20.0),
            unit="%",
            status="elevated" if acoustic["clipping_ratio"] > 0.02 else "normal",
            interpretation="Measures waveform saturation that can distort spoof detection.",
        ),
    ]

    result = AudioForensicsResult(
        sample_rate=orig_sr,
        channels=channels,
        duration_sec=round(duration_sec, 2),
        codec=codec,
        rms_mean=acoustic["rms_mean"],
        rms_std=acoustic["rms_std"],
        silence_ratio=acoustic["silence_ratio"],
        spectral_centroid_hz=acoustic["spectral_centroid_hz"],
        spectral_rolloff_hz=acoustic["spectral_rolloff_hz"],
        spectral_flatness=acoustic["spectral_flatness"],
        high_freq_energy_ratio=acoustic["high_freq_energy_ratio"],
        zero_crossing_rate=acoustic["zero_crossing_rate"],
        clipping_ratio=acoustic["clipping_ratio"],
        bandwidth_cutoff_hz=acoustic["bandwidth_cutoff_hz"],
        heuristic_risk=heuristic_risk,
        segments=segments,
        indicators=indicators,
        artifacts=artifacts,
    )
    return result, model_scores
