/**
 * Read-only runtime constants mirroring backend/app/core/config.py,
 * backend/app/core/security.py, and backend/app/core/rate_limit.py.
 * Backend currently does not expose a public /api/config endpoint;
 * update here if server environment overrides change defaults.
 */
export const BACKEND_DEFAULTS = {
  maxImageMb: 25,
  maxVideoMb: 200,
  maxAudioMb: 50,
  maxBatchFiles: 12,
  maxImagePixels: 25_000_000,
  allowedImageExtensions: [".jpg", ".jpeg", ".png", ".webp", ".bmp"],
  allowedVideoExtensions: [".mp4", ".avi", ".mov", ".mkv", ".webm"],
  allowedAudioExtensions: [".wav", ".mp3", ".flac", ".m4a", ".ogg", ".aac", ".opus"],
  rateLimitAuthPerMin: 15,
  rateLimitAnalyzePerMin: 25,
  planQuotas: {
    free: 50,
    pro: 1000,
    enterprise: 25000,
  },
  retentionSummary:
    "Uploaded videos and audio clips are decoded from a temporary file and deleted immediately after analysis. Resized images (max 1280px), generated heatmaps, ELA/FFT/noise maps, face crops, and spectrograms are stored under data/artifacts/ until you delete the case record. No automatic TTL expiration job is configured.",
  repoUrl: "https://github.com/Anurag637/Deepfake-Detection",
  licenseName: "MIT",
} as const;

export const IMAGE_ACCEPT = "image/jpeg,image/png,image/webp,image/bmp";
export const VIDEO_ACCEPT =
  "video/mp4,video/webm,video/quicktime,video/x-msvideo,video/x-matroska";
export const AUDIO_ACCEPT =
  "audio/wav,audio/mpeg,audio/flac,audio/mp4,audio/ogg,audio/aac,audio/opus";

export const SANDBOX_PLANS = [
  {
    id: "free" as const,
    name: "Starter",
    monthlyQuota: BACKEND_DEFAULTS.planQuotas.free,
    apiAccess: "Available when signed in",
    batchLimit: `${BACKEND_DEFAULTS.maxBatchFiles} files`,
    exports: "PDF and JSON reports",
    support: "Community (GitHub issues)",
    billingNote: "Sandbox tier — no payment collected",
  },
  {
    id: "pro" as const,
    name: "Pro",
    monthlyQuota: BACKEND_DEFAULTS.planQuotas.pro,
    apiAccess: "Available when signed in",
    batchLimit: `${BACKEND_DEFAULTS.maxBatchFiles} files`,
    exports: "PDF and JSON reports",
    support: "Self-hosted",
    billingNote: "Sandbox tier — switch freely to test quota UX",
  },
  {
    id: "enterprise" as const,
    name: "Enterprise",
    monthlyQuota: BACKEND_DEFAULTS.planQuotas.enterprise,
    apiAccess: "Available when signed in",
    batchLimit: `${BACKEND_DEFAULTS.maxBatchFiles} files`,
    exports: "PDF and JSON reports",
    support: "Self-hosted / on-prem",
    billingNote: "Sandbox tier — no invoice or card form",
  },
] as const;

export const ESTIMATE_DISCLAIMER =
  "Higher means more signs of manipulation. It is not proof.";

export const METADATA_DISCLAIMER =
  "Missing metadata is not evidence of fakery. Social platforms and messaging apps routinely strip EXIF tags during re-compression.";
