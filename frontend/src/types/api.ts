export type MediaType = "image" | "video" | "audio" | "webcam";
export type VerdictType =
  | "Authentic"
  | "Inconclusive"
  | "Suspicious"
  | "Likely Manipulated";
export type RiskLevel = "low" | "moderate" | "high" | "critical";

export interface ModelScore {
  model_key: string;
  hf_id: string;
  display_name: string;
  short_name: string;
  architecture: string;
  modality: "image" | "audio";
  weight: number;
  fake_probability: number;
  real_probability: number;
  predicted_label: string;
  latency_ms: number;
  device: string;
  raw_labels: Record<string, number>;
  error: string | null;
}

export interface FaceRegion {
  index: number;
  bbox: [number, number, number, number];
  detector: string;
  crop_artifact: string | null;
  fake_probability: number | null;
  model_scores: ModelScore[];
}

export interface SignalIndicator {
  name: string;
  category: string;
  value: number;
  normalized_risk: number;
  unit: string;
  status: "normal" | "elevated" | "anomalous" | "info";
  interpretation: string;
}

export interface ImageForensicsResult {
  ela_mean: number;
  ela_std: number;
  ela_max: number;
  ela_hotspot_ratio: number;
  fft_high_freq_ratio: number;
  fft_radial_slope: number;
  fft_periodic_peak_score: number;
  noise_variance: number;
  noise_kurtosis: number;
  noise_uniformity_score: number;
  sharpness_laplacian: number;
  color_channel_corr: number;
  heuristic_risk: number;
  indicators: SignalIndicator[];
  artifacts: Record<string, string>;
}

export interface MetadataReport {
  format: string | null;
  mode: string | null;
  width: number | null;
  height: number | null;
  aspect_ratio: string | null;
  file_size_bytes: number;
  sha256_hash: string;
  has_exif: boolean;
  camera_make: string | null;
  camera_model: string | null;
  software: string | null;
  datetime_original: string | null;
  has_c2pa_hint: boolean;
  ai_software_markers: string[];
  exif_tags: Record<string, string>;
  container_info: Record<string, unknown>;
}

export interface FrameScore {
  frame_index: number;
  timestamp_sec: number;
  fake_probability: number;
  face_detected: boolean;
  face_count: number;
  face_fake_probability: number | null;
  model_probs: Record<string, number>;
  sharpness: number;
  motion_diff: number | null;
  keyframe_artifact: string | null;
  ela_mean: number | null;
}

export interface TemporalAnalysis {
  frames_sampled: number;
  total_frames_estimate: number;
  source_fps: number;
  duration_sec: number;
  faces_detected_frames: number;
  mean_fake_prob: number;
  max_fake_prob: number;
  p90_fake_prob: number;
  std_fake_prob: number;
  fake_frame_ratio: number;
  temporal_flicker_score: number;
  peak_timestamp_sec: number;
  frames: FrameScore[];
}

export interface AudioSegmentScore {
  segment_index: number;
  start_sec: number;
  end_sec: number;
  fake_probability: number;
  rms_db: number;
  is_silent: boolean;
}

export interface AudioForensicsResult {
  sample_rate: number;
  channels: number;
  duration_sec: number;
  codec: string | null;
  rms_mean: number;
  rms_std: number;
  silence_ratio: number;
  spectral_centroid_hz: number;
  spectral_rolloff_hz: number;
  spectral_flatness: number;
  high_freq_energy_ratio: number;
  zero_crossing_rate: number;
  clipping_ratio: number;
  bandwidth_cutoff_hz: number;
  heuristic_risk: number;
  segments: AudioSegmentScore[];
  indicators: SignalIndicator[];
  artifacts: Record<string, string>;
}

export interface FindingItem {
  severity: "info" | "low" | "medium" | "high";
  title: string;
  detail: string;
  source: string;
}

export interface AnalysisResponse {
  id: string;
  created_at: string;
  filename: string;
  media_type: MediaType;
  mime_type: string;
  file_size_bytes: number;
  sha256_hash: string;
  width: number | null;
  height: number | null;
  duration_sec: number | null;

  verdict: VerdictType;
  risk_level: RiskLevel;
  fake_probability: number;
  authenticity_score: number;
  confidence: number;
  agreement_score: number;
  processing_ms: number;
  summary: string;
  is_starred: boolean;
  notes: string;

  neural_score: number | null;
  face_score: number | null;
  audio_score: number | null;
  forensic_heuristic_score: number | null;
  fusion_breakdown: Record<string, number>;

  model_scores: ModelScore[];
  audio_model_scores: ModelScore[];
  faces: FaceRegion[];
  image_forensics: ImageForensicsResult | null;
  audio_forensics: AudioForensicsResult | null;
  temporal: TemporalAnalysis | null;
  metadata: MetadataReport | null;
  findings: FindingItem[];
  artifacts: Record<string, string>;
  thumbnail_url: string | null;
  saliency_method: string | null;
}

export interface BatchAnalysisResponse {
  batch_id: string;
  total: number;
  succeeded: number;
  failed: number;
  results: AnalysisResponse[];
  errors: Array<{ filename: string; error: string }>;
}

export interface JobStatus {
  job_id: string;
  status: "queued" | "running" | "completed" | "failed";
  progress: number;
  stage: string;
  filename: string;
  media_type: MediaType;
  created_at: string;
  analysis_id: string | null;
  result: AnalysisResponse | null;
  error: string | null;
}

export interface HistoryItemSummary {
  id: string;
  created_at: string;
  filename: string;
  media_type: MediaType;
  file_size_bytes: number;
  sha256_hash: string;
  verdict: VerdictType;
  risk_level: RiskLevel;
  fake_probability: number;
  authenticity_score: number;
  confidence: number;
  agreement_score: number;
  processing_ms: number;
  is_starred: boolean;
  thumbnail_url: string | null;
  summary: string;
}

export interface HistoryListResponse {
  items: HistoryItemSummary[];
  total: number;
  page: number;
  page_size: number;
}

export interface HistoryStats {
  total_scans: number;
  by_verdict: Record<string, number>;
  by_media_type: Record<string, number>;
  avg_fake_probability: number;
  avg_processing_ms: number;
  flagged_count: number;
  starred_count: number;
}

export interface ModelInfoResponse {
  key: string;
  hf_id: string;
  display_name: string;
  short_name: string;
  modality: "image" | "audio";
  architecture: string;
  output_mode: string;
  size_mb: number;
  license: string;
  enabled: boolean;
  weight: number;
  loaded: boolean;
  cached_locally: boolean;
  device: string | null;
  load_time_ms: number | null;
  last_error: string | null;
  specialty: string;
  description: string;
  caveat: string | null;
  source_url: string;
}

export interface SettingsPayload {
  enabled_models: Record<string, boolean>;
  model_weights: Record<string, number>;
  fake_threshold: number;
  suspicious_threshold: number;
  video_sample_fps: number;
  video_max_frames: number;
  enable_saliency: boolean;
  analyze_faces: boolean;
  analyze_video_audio: boolean;
}

export interface HealthResponse {
  status: string;
  version: string;
  device: string;
  gpu_name: string | null;
  gpu_memory_gb: number | null;
  cuda_available: boolean;
  loaded_models: string[];
  total_scans: number;
  ffmpeg_via_pyav: boolean;
}

export type PlanType = "free" | "pro" | "enterprise";

export interface UserProfile {
  id: string;
  email: string;
  full_name: string;
  role: string;
  plan: PlanType;
  monthly_scan_quota: number;
  scans_this_month: number;
  active_api_keys: number;
  created_at: string;
  last_login_at: string | null;
}

export interface AuthResponse {
  access_token: string;
  token_type: string;
  user: UserProfile;
}

export interface ApiKeyResponse {
  id: string;
  name: string;
  key_prefix: string;
  created_at: string;
  last_used_at: string | null;
  request_count: number;
  revoked_at: string | null;
  is_active: boolean;
}

export interface ApiKeyCreatedResponse extends ApiKeyResponse {
  secret_key: string;
}

export interface DailyVolumePoint {
  date: string;
  scans: number;
  flagged: number;
}

export interface RecentCaseItem {
  id: string;
  filename: string;
  media_type: string;
  source: string;
  verdict: string;
  fake_probability: number;
  authenticity_score: number;
  processing_ms: number;
  created_at: string;
  thumbnail_url: string | null;
}

export interface AnalyticsOverviewResponse {
  total_scans: number;
  scans_this_month: number;
  monthly_scan_quota: number;
  flagged_count: number;
  avg_authenticity_score: number;
  avg_processing_ms: number;
  active_api_keys: number;
  daily_volume: DailyVolumePoint[];
  by_verdict: Record<string, number>;
  by_media_type: Record<string, number>;
  by_source: Record<string, number>;
  recent_cases: RecentCaseItem[];
}
