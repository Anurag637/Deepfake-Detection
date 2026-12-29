from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[3]


class ModelSpec(BaseModel):
    key: str
    hf_id: str
    display_name: str
    short_name: str
    modality: Literal["image", "audio"]
    architecture: str
    output_mode: Literal["softmax_named", "sigmoid_single"]
    fake_labels: list[str] = Field(default_factory=list)
    real_labels: list[str] = Field(default_factory=list)
    size_mb: float
    license: str
    default_enabled: bool
    default_weight: float
    specialty: str
    description: str
    caveat: str | None = None
    source_url: str


MODEL_SPECS: dict[str, ModelSpec] = {
    "community_forensics_vit": ModelSpec(
        key="community_forensics_vit",
        hf_id="buildborderless/CommunityForensics-DeepfakeDet-ViT",
        display_name="CommunityForensics ViT-Small (CVPR 2025)",
        short_name="CF-ViT",
        modality="image",
        architecture="ViT-Small (384×384, single-logit sigmoid)",
        output_mode="sigmoid_single",
        size_mb=83.2,
        license="MIT",
        default_enabled=True,
        default_weight=0.34,
        specialty="Multi-generator GAN & diffusion forensics",
        description=(
            "Trained on 2.7M samples across 4,803 generative models "
            "(Park & Owens, CVPR 2025). Strong cross-generator generalization."
        ),
        source_url="https://huggingface.co/buildborderless/CommunityForensics-DeepfakeDet-ViT",
    ),
    "siglip_deepfake_v1": ModelSpec(
        key="siglip_deepfake_v1",
        hf_id="prithivMLmods/deepfake-detector-model-v1",
        display_name="SigLIP-512 Deepfake Detector v1",
        short_name="SigLIP-512",
        modality="image",
        architecture="SigLIP-Base-Patch16-512",
        output_mode="softmax_named",
        fake_labels=["fake", "deepfake", "artificial", "synthetic"],
        real_labels=["real", "realism", "human", "authentic"],
        size_mb=354.4,
        license="Apache-2.0",
        default_enabled=True,
        default_weight=0.28,
        specialty="High-resolution semantic & face deepfakes",
        description=(
            "Vision-language SigLIP encoder fine-tuned at 512×512 resolution "
            "for real vs. synthetic media classification."
        ),
        caveat="Marked experimental by model author; combine in ensemble.",
        source_url="https://huggingface.co/prithivMLmods/deepfake-detector-model-v1",
    ),
    "vit_deepfake_v2": ModelSpec(
        key="vit_deepfake_v2",
        hf_id="prithivMLmods/Deep-Fake-Detector-v2-Model",
        display_name="ViT Deepfake Detector v2",
        short_name="ViT-v2",
        modality="image",
        architecture="ViT-Base-Patch16-224",
        output_mode="softmax_named",
        fake_labels=["deepfake", "fake", "artificial"],
        real_labels=["realism", "real", "human"],
        size_mb=327.3,
        license="Apache-2.0",
        default_enabled=True,
        default_weight=0.20,
        specialty="Portrait & face-swap realism cues",
        description=(
            "Vision Transformer fine-tuned on face deepfake vs. realism corpora, "
            "capturing lighting, blending, and skin-texture inconsistencies."
        ),
        source_url="https://huggingface.co/prithivMLmods/Deep-Fake-Detector-v2-Model",
    ),
    "swin_sdxl_detector": ModelSpec(
        key="swin_sdxl_detector",
        hf_id="Organika/sdxl-detector",
        display_name="Swin SDXL / AI-Art Detector",
        short_name="Swin-SDXL",
        modality="image",
        architecture="Swin Transformer",
        output_mode="softmax_named",
        fake_labels=["artificial", "fake", "ai"],
        real_labels=["human", "real"],
        size_mb=331.4,
        license="CC-BY-NC-3.0",
        default_enabled=True,
        default_weight=0.18,
        specialty="Diffusion, SDXL & synthetic art",
        description=(
            "Hierarchical Swin Transformer fine-tuned on real Wikimedia vs. "
            "SDXL-generated pairs to catch diffusion-based synthesis."
        ),
        caveat="Non-commercial license (CC-BY-NC-3.0); suitable for research/education.",
        source_url="https://huggingface.co/Organika/sdxl-detector",
    ),
    "vit_dima806": ModelSpec(
        key="vit_dima806",
        hf_id="dima806/deepfake_vs_real_image_detection",
        display_name="ViT Face Deepfake (Legacy Baseline)",
        short_name="ViT-dima806",
        modality="image",
        architecture="ViT-Base-Patch16-224",
        output_mode="softmax_named",
        fake_labels=["fake", "deepfake"],
        real_labels=["real"],
        size_mb=327.3,
        license="Apache-2.0",
        default_enabled=False,
        default_weight=0.15,
        specialty="Classic face-swap datasets",
        description="Widely cited community ViT baseline for real vs. fake face images.",
        caveat="Author explicitly warns of concept drift on newer generators; disabled by default.",
        source_url="https://huggingface.co/dima806/deepfake_vs_real_image_detection",
    ),
    "ast_asvspoof5": ModelSpec(
        key="ast_asvspoof5",
        hf_id="MattyB95/AST-ASVspoof5-Synthetic-Voice-Detection",
        display_name="AST ASVspoof5 Synthetic Voice Detector",
        short_name="AST-ASVspoof5",
        modality="audio",
        architecture="Audio Spectrogram Transformer (128 Mel bins)",
        output_mode="softmax_named",
        fake_labels=["spoof", "fake", "synthetic", "aivoice"],
        real_labels=["bonafide", "real", "human"],
        size_mb=328.8,
        license="BSD-3-Clause",
        default_enabled=True,
        default_weight=0.40,
        specialty="ASVspoof 5 neural codecs & spectrogram artifacts",
        description=(
            "Audio Spectrogram Transformer trained on ASVspoof 5 to detect modern "
            "neural vocoders and TTS synthesis from 2D time-frequency spectrogram patches."
        ),
        caveat="Complementary spectrogram architecture; pair with Wav2Vec2-XLSR for best coverage.",
        source_url="https://huggingface.co/MattyB95/AST-ASVspoof5-Synthetic-Voice-Detection",
    ),
    "wav2vec2_xlsr_deepfake": ModelSpec(
        key="wav2vec2_xlsr_deepfake",
        hf_id="garystafford/wav2vec2-deepfake-voice-detector",
        display_name="Wav2Vec2-Large XLSR-53 Voice Detector",
        short_name="XLSR-53",
        modality="audio",
        architecture="Wav2Vec2-Large-XLSR-53 (16 kHz multilingual)",
        output_mode="softmax_named",
        fake_labels=["fake", "spoof", "deepfake", "synthetic"],
        real_labels=["real", "bonafide", "human"],
        size_mb=1204.4,
        license="Apache-2.0",
        default_enabled=True,
        default_weight=0.40,
        specialty="Multilingual speech & modern TTS (ElevenLabs, Polly, Kokoro)",
        description=(
            "Cross-lingual XLSR-53 (315M params, pre-trained across 53 languages including Hindi) "
            "fine-tuned on modern synthetic TTS and voice cloning datasets."
        ),
        caveat="Larger checkpoint (1.2 GB); first scan downloads weights once into local cache.",
        source_url="https://huggingface.co/garystafford/wav2vec2-deepfake-voice-detector",
    ),
    "wav2vec2_audio_v2": ModelSpec(
        key="wav2vec2_audio_v2",
        hf_id="MelodyMachine/Deepfake-audio-detection-V2",
        display_name="Wav2Vec2 Audio Deepfake Detector v2",
        short_name="Wav2Vec2-v2",
        modality="audio",
        architecture="Wav2Vec2-Base (16 kHz)",
        output_mode="softmax_named",
        fake_labels=["fake", "spoof", "deepfake", "synthetic"],
        real_labels=["real", "bonafide", "human"],
        size_mb=360.8,
        license="Apache-2.0",
        default_enabled=True,
        default_weight=0.20,
        specialty="Fast secondary English TTS cross-check",
        description=(
            "Lightweight Wav2Vec2-base speech classifier acting as a fast secondary check "
            "alongside AST-ASVspoof5 and XLSR-53."
        ),
        caveat="Base English checkpoint can miss multilingual/Hindi or newer neural TTS; kept at 0.20 weight.",
        source_url="https://huggingface.co/MelodyMachine/Deepfake-audio-detection-V2",
    ),
    "wav2vec2_audio_v1": ModelSpec(
        key="wav2vec2_audio_v1",
        hf_id="mo-thecreator/Deepfake-audio-detection",
        display_name="Wav2Vec2 Audio Deepfake Detector v1 (Legacy)",
        short_name="Wav2Vec2-v1",
        modality="audio",
        architecture="Wav2Vec2-Base (16 kHz)",
        output_mode="softmax_named",
        fake_labels=["fake", "spoof", "deepfake"],
        real_labels=["real", "bonafide", "human"],
        size_mb=360.8,
        license="Apache-2.0",
        default_enabled=False,
        default_weight=0.15,
        specialty="Optional legacy cross-check",
        description="Upstream Wav2Vec2-base audio deepfake classifier (optional).",
        source_url="https://huggingface.co/mo-thecreator/Deepfake-audio-detection",
    ),
}

ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
ALLOWED_AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".m4a", ".ogg", ".aac", ".opus"}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="VERILENS_",
        env_file=".env",
        extra="ignore",
    )

    app_name: str = "VeriLens AI — Deepfake Forensics Studio"
    app_version: str = "2.0.0"
    api_prefix: str = "/api"
    debug: bool = False

    data_dir: Path = PROJECT_ROOT / "data"
    artifacts_dir: Path = PROJECT_ROOT / "data" / "artifacts"
    db_path: Path = PROJECT_ROOT / "data" / "verilens.db"
    frontend_dist_dir: Path = PROJECT_ROOT / "frontend" / "dist"

    # Compute settings: auto | cuda | cpu
    device: str = "auto"
    use_fp16_on_cuda: bool = True
    preload_models: bool = False
    offline_only: bool = False

    # Upload limits (bytes)
    max_image_mb: int = 25
    max_video_mb: int = 200
    max_audio_mb: int = 50
    max_batch_files: int = 12
    max_image_pixels: int = 25_000_000

    # Security hardening (set VERILENS_REQUIRE_AUTH=true and VERILENS_COOKIE_SECURE=true in public prod)
    require_auth: bool = False
    cookie_secure: bool = False
    rate_limit_auth_per_min: int = 15
    rate_limit_analyze_per_min: int = 25

    # Default forensic settings
    default_fake_threshold: float = 0.55
    default_suspicious_threshold: float = 0.35
    default_video_sample_fps: float = 1.0
    default_video_max_frames: int = 24
    default_enable_saliency: bool = True
    default_analyze_faces: bool = True
    default_analyze_video_audio: bool = True

    cors_origins: list[str] = Field(
        default_factory=lambda: [
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:8000",
            "http://127.0.0.1:8000",
        ]
    )

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)


settings = Settings()
settings.ensure_dirs()
