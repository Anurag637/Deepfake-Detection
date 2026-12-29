import type {
  AnalysisResponse,
  AnalyticsOverviewResponse,
  HealthResponse,
  HistoryListResponse,
  JobStatus,
  ModelInfoResponse,
  SettingsPayload,
} from "../types/api";
import {
  computeLocalStats,
  deleteLocalRecord,
  getAllLocalRecords,
  getLocalRecord,
  saveLocalAnalysis,
  toHistorySummary,
} from "./localHistory";

const DEFAULT_HF_SPACE_URL = "https://shiva-1pandey-verilens-ai.hf.space";
const isHostedStaticFrontend =
  typeof window !== "undefined" &&
  (window.location.hostname.endsWith(".vercel.app") ||
    window.location.hostname.endsWith(".pages.dev") ||
    window.location.hostname.endsWith(".netlify.app") ||
    window.location.hostname.endsWith(".hf.space"));

export const HF_SPACE_URL = (
  (import.meta.env.VITE_HF_SPACE_URL ?? "").trim() ||
  (isHostedStaticFrontend ? DEFAULT_HF_SPACE_URL : "")
).replace(/\/+$/, "");
export const IS_HF_SPACE_MODE = HF_SPACE_URL.length > 0;

const SETTINGS_STORAGE_KEY = "vl_hf_pipeline_settings_v1";
const HF_TOKEN_SESSION_KEY = "vl_hf_user_token";

export function getHfUserToken(): string {
  try {
    return window.sessionStorage.getItem(HF_TOKEN_SESSION_KEY) ?? "";
  } catch {
    return "";
  }
}

export function setHfUserToken(token: string): void {
  try {
    const clean = token.trim();
    if (clean) window.sessionStorage.setItem(HF_TOKEN_SESSION_KEY, clean);
    else window.sessionStorage.removeItem(HF_TOKEN_SESSION_KEY);
  } catch {
    // ignore
  }
}

function hfAuthHeaders(): Record<string, string> {
  const tok = getHfUserToken();
  return tok ? { Authorization: `Bearer ${tok}` } : {};
}

const DEFAULT_HF_SETTINGS: SettingsPayload = {
  enabled_models: {},
  model_weights: {},
  fake_threshold: 0.55,
  suspicious_threshold: 0.35,
  video_sample_fps: 1.0,
  video_max_frames: 10,
  enable_saliency: true,
  analyze_faces: true,
  analyze_video_audio: true,
};

const pdfUrlCache = new Map<string, string>();
const hfJobs = new Map<string, JobStatus>();

export function getCachedPdfUrl(id: string): string | null {
  return pdfUrlCache.get(id) ?? null;
}

export async function resolveHfPdfUrl(id: string): Promise<string | null> {
  const cached = pdfUrlCache.get(id);
  if (cached) return cached;
  const rec = await getLocalRecord(id);
  if (rec?.pdfUrl) {
    pdfUrlCache.set(id, rec.pdfUrl);
    return rec.pdfUrl;
  }
  return null;
}

export function getHfSettings(): SettingsPayload {
  try {
    const raw = window.localStorage.getItem(SETTINGS_STORAGE_KEY);
    if (raw) {
      return { ...DEFAULT_HF_SETTINGS, ...(JSON.parse(raw) as Partial<SettingsPayload>) };
    }
  } catch {
    // ignore
  }
  return DEFAULT_HF_SETTINGS;
}

export function saveHfSettings(next: SettingsPayload): SettingsPayload {
  try {
    window.localStorage.setItem(SETTINGS_STORAGE_KEY, JSON.stringify(next));
  } catch {
    // ignore
  }
  return next;
}

interface GradioFileRef {
  path: string;
  url?: string;
  orig_name?: string;
  meta: { _type: "gradio.FileData" };
}

function toAbsoluteGradioUrl(maybeRel?: string | null): string | null {
  if (!maybeRel) return null;
  if (maybeRel.startsWith("http://") || maybeRel.startsWith("https://")) return maybeRel;
  if (maybeRel.startsWith("/")) return `${HF_SPACE_URL}${maybeRel}`;
  return `${HF_SPACE_URL}/gradio_api/file=${maybeRel}`;
}

async function uploadToGradio(file: File | Blob, filename: string): Promise<GradioFileRef> {
  const fd = new FormData();
  fd.append("files", file, filename);
  const res = await fetch(`${HF_SPACE_URL}/gradio_api/upload`, {
    method: "POST",
    headers: { ...hfAuthHeaders() },
    body: fd,
  });
  if (!res.ok) {
    throw new Error(`Upload to ZeroGPU backend failed (${res.status}).`);
  }
  const paths = (await res.json()) as string[];
  if (!Array.isArray(paths) || !paths[0]) {
    throw new Error("Upload succeeded but server returned no file path.");
  }
  return {
    path: paths[0],
    orig_name: filename,
    meta: { _type: "gradio.FileData" },
  };
}

async function callGradioEndpoint<T = unknown[]>(
  apiName: string,
  data: unknown[],
  signal?: AbortSignal
): Promise<T> {
  const startRes = await fetch(`${HF_SPACE_URL}/gradio_api/call/${apiName}`, {
    method: "POST",
    headers: { "Content-Type": "application/json", ...hfAuthHeaders() },
    body: JSON.stringify({ data }),
    signal,
  });
  if (!startRes.ok) {
    const txt = await startRes.text().catch(() => "");
    throw new Error(`ZeroGPU request failed (${startRes.status}): ${txt || startRes.statusText}`);
  }
  const { event_id: eventId } = (await startRes.json()) as { event_id?: string };
  if (!eventId) {
    throw new Error("ZeroGPU endpoint did not return an event ID.");
  }

  const sseRes = await fetch(`${HF_SPACE_URL}/gradio_api/call/${apiName}/${eventId}`, {
    headers: { Accept: "text/event-stream", ...hfAuthHeaders() },
    signal,
  });
  if (!sseRes.ok || !sseRes.body) {
    throw new Error(`ZeroGPU stream failed (${sseRes.status}).`);
  }

  const reader = sseRes.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const blocks = buffer.split("\n\n");
    buffer = blocks.pop() ?? "";

    for (const block of blocks) {
      let eventType = "message";
      const dataLines: string[] = [];
      for (const line of block.split("\n")) {
        if (line.startsWith("event:")) eventType = line.slice(6).trim();
        else if (line.startsWith("data:")) dataLines.push(line.slice(5).trim());
      }
      const rawData = dataLines.join("\n");
      if (eventType === "complete") {
        return JSON.parse(rawData) as T;
      }
      if (eventType === "error") {
        let msg = rawData || "ZeroGPU analysis failed.";
        try {
          const parsed = JSON.parse(rawData);
          if (typeof parsed?.message === "string") msg = parsed.message;
          else if (typeof parsed?.error === "string") msg = parsed.error;
        } catch {
          // keep rawData
        }
        throw new Error(msg);
      }
    }
  }
  throw new Error("Connection closed before ZeroGPU returned a result.");
}

function extractPdfUrl(fileOutput: unknown): string | null {
  if (!fileOutput || typeof fileOutput !== "object") return null;
  const rec = fileOutput as { url?: string; path?: string };
  return toAbsoluteGradioUrl(rec.url ?? rec.path ?? null);
}

export async function hfHealth(): Promise<HealthResponse> {
  const [payload] = await callGradioEndpoint<[HealthResponse]>("api_health", []);
  return payload;
}

export async function hfListModels(): Promise<ModelInfoResponse[]> {
  const [payload] = await callGradioEndpoint<[ModelInfoResponse[]]>("api_list_models", []);
  return payload;
}

export async function hfAnalyzeImage(file: File | Blob, filename = "image.jpg", persist = true): Promise<AnalysisResponse> {
  const cfg = getHfSettings();
  const ref = await uploadToGradio(file, filename);
  const [analysis, pdfOut] = await callGradioEndpoint<[AnalysisResponse, unknown]>(
    "api_analyze_image",
    [ref, persist ? cfg.enable_saliency : false, cfg.analyze_faces]
  );
  const pdfUrl = extractPdfUrl(pdfOut);
  if (pdfUrl) pdfUrlCache.set(analysis.id, pdfUrl);
  if (persist) {
    await saveLocalAnalysis(analysis, pdfUrl);
  }
  return analysis;
}

function startAsyncHfJob(
  mediaType: "video" | "audio",
  file: File,
  run: (update: (p: number, stage: string) => void) => Promise<{ analysis: AnalysisResponse; pdfUrl: string | null }>
): JobStatus {
  const jobId = `hf_${Date.now()}_${Math.random().toString(16).slice(2, 10)}`;
  const initial: JobStatus = {
    job_id: jobId,
    status: "running",
    progress: 12,
    stage: `Uploading ${mediaType} to ZeroGPU Space…`,
    filename: file.name,
    media_type: mediaType,
    created_at: new Date().toISOString(),
    analysis_id: null,
    result: null,
    error: null,
  };
  hfJobs.set(jobId, initial);

  const update = (progress: number, stage: string) => {
    const cur = hfJobs.get(jobId);
    if (cur) hfJobs.set(jobId, { ...cur, progress, stage });
  };

  void run(update)
    .then(async ({ analysis, pdfUrl }) => {
      if (pdfUrl) pdfUrlCache.set(analysis.id, pdfUrl);
      await saveLocalAnalysis(analysis, pdfUrl);
      hfJobs.set(jobId, {
        ...initial,
        status: "completed",
        progress: 100,
        stage: "Analysis complete",
        analysis_id: analysis.id,
        result: analysis,
      });
    })
    .catch((err) => {
      hfJobs.set(jobId, {
        ...initial,
        status: "failed",
        progress: 100,
        stage: "Failed",
        error: err instanceof Error ? err.message : "ZeroGPU analysis failed.",
      });
    });

  return initial;
}

export function hfStartVideoJob(file: File): JobStatus {
  return startAsyncHfJob("video", file, async (update) => {
    const cfg = getHfSettings();
    const ref = await uploadToGradio(file, file.name);
    update(35, "Queued on ZeroGPU Space (decoding frames and analyzing audio)…");
    const [analysis, pdfOut] = await callGradioEndpoint<[AnalysisResponse, unknown]>(
      "api_analyze_video",
      [ref, Math.min(24, Math.max(4, cfg.video_max_frames)), cfg.analyze_video_audio]
    );
    return { analysis, pdfUrl: extractPdfUrl(pdfOut) };
  });
}

export function hfStartAudioJob(file: File): JobStatus {
  return startAsyncHfJob("audio", file, async (update) => {
    const ref = await uploadToGradio(file, file.name);
    update(40, "Queued on ZeroGPU Space (running 3-model audio ensemble)…");
    const [analysis, pdfOut] = await callGradioEndpoint<[AnalysisResponse, unknown]>(
      "api_analyze_audio",
      [ref]
    );
    return { analysis, pdfUrl: extractPdfUrl(pdfOut) };
  });
}

export function hfGetJob(jobId: string): JobStatus {
  const job = hfJobs.get(jobId);
  if (!job) throw new Error("Job not found in this browser session.");
  return job;
}

export async function hfListHistory(params: {
  q?: string;
  media_type?: string;
  verdict?: string;
  starred_only?: boolean;
  sort_by?: string;
  sort_dir?: string;
  page?: number;
  page_size?: number;
}): Promise<HistoryListResponse> {
  const all = (await getAllLocalRecords()).map((r) => r.analysis);
  const q = (params.q ?? "").trim().toLowerCase();
  let filtered = all.filter((a) => {
    if (q && !`${a.filename} ${a.sha256_hash} ${a.summary}`.toLowerCase().includes(q)) return false;
    if (params.media_type && params.media_type !== "all" && a.media_type !== params.media_type) return false;
    if (params.verdict && params.verdict !== "all" && a.verdict !== params.verdict) return false;
    if (params.starred_only && !a.is_starred) return false;
    return true;
  });

  const dir = params.sort_dir === "asc" ? 1 : -1;
  const sortBy = params.sort_by ?? "created_at";
  filtered.sort((a, b) => {
    if (sortBy === "filename") return a.filename.localeCompare(b.filename) * dir;
    if (sortBy === "fake_probability") return (a.fake_probability - b.fake_probability) * dir;
    if (sortBy === "authenticity_score") return (a.authenticity_score - b.authenticity_score) * dir;
    return (new Date(a.created_at).getTime() - new Date(b.created_at).getTime()) * dir;
  });

  const page = Math.max(1, params.page ?? 1);
  const pageSize = Math.max(1, params.page_size ?? 20);
  const start = (page - 1) * pageSize;
  return {
    items: filtered.slice(start, start + pageSize).map(toHistorySummary),
    total: filtered.length,
    page,
    page_size: pageSize,
  };
}

export async function hfHistoryStats() {
  return computeLocalStats(await getAllLocalRecords());
}

export async function hfGetHistoryItem(id: string): Promise<AnalysisResponse> {
  const rec = await getLocalRecord(id);
  if (!rec) throw new Error("Analysis not found in this browser's history.");
  if (rec.pdfUrl) pdfUrlCache.set(id, rec.pdfUrl);
  return rec.analysis;
}

export async function hfUpdateHistoryItem(
  id: string,
  body: { is_starred?: boolean; notes?: string }
): Promise<AnalysisResponse> {
  const rec = await getLocalRecord(id);
  if (!rec) throw new Error("Analysis not found in this browser's history.");
  const updated: AnalysisResponse = {
    ...rec.analysis,
    is_starred: body.is_starred ?? rec.analysis.is_starred,
    notes: body.notes ?? rec.analysis.notes,
  };
  await saveLocalAnalysis(updated, rec.pdfUrl ?? null);
  return updated;
}

export async function hfDeleteHistoryItem(id: string): Promise<{ deleted: boolean; id: string }> {
  await deleteLocalRecord(id);
  pdfUrlCache.delete(id);
  return { deleted: true, id };
}

export async function hfAnalyticsOverview(days = 14): Promise<AnalyticsOverviewResponse> {
  const records = await getAllLocalRecords();
  const stats = computeLocalStats(records);
  const today = new Date();
  const buckets = new Map<string, { scans: number; flagged: number }>();
  for (let i = days - 1; i >= 0; i--) {
    const d = new Date(Date.UTC(today.getUTCFullYear(), today.getUTCMonth(), today.getUTCDate() - i));
    buckets.set(d.toISOString().slice(0, 10), { scans: 0, flagged: 0 });
  }
  const by_source: Record<string, number> = {};
  let sumAuth = 0;
  for (const { analysis: a } of records) {
    sumAuth += a.authenticity_score;
    const dk = a.created_at.slice(0, 10);
    const b = buckets.get(dk);
    if (b) {
      b.scans += 1;
      if (a.verdict === "Suspicious" || a.verdict === "Likely Manipulated") b.flagged += 1;
    }
    by_source["hf-space"] = (by_source["hf-space"] ?? 0) + 1;
  }
  const sorted = records
    .map((r) => r.analysis)
    .sort((a, b) => new Date(b.created_at).getTime() - new Date(a.created_at).getTime());

  return {
    total_scans: stats.total_scans,
    scans_this_month: stats.total_scans,
    monthly_scan_quota: 50,
    flagged_count: stats.flagged_count,
    avg_authenticity_score: stats.total_scans > 0 ? Math.round((sumAuth / stats.total_scans) * 10) / 10 : 0,
    avg_processing_ms: stats.avg_processing_ms,
    active_api_keys: 0,
    daily_volume: Array.from(buckets.entries()).map(([k, v]) => ({
      date: k.slice(5),
      scans: v.scans,
      flagged: v.flagged,
    })),
    by_verdict: stats.by_verdict,
    by_media_type: stats.by_media_type,
    by_source,
    recent_cases: sorted.slice(0, 8).map((a) => ({
      id: a.id,
      filename: a.filename,
      media_type: a.media_type,
      source: "browser",
      verdict: a.verdict,
      fake_probability: a.fake_probability,
      authenticity_score: a.authenticity_score,
      processing_ms: a.processing_ms,
      created_at: a.created_at,
      thumbnail_url: a.thumbnail_url,
    })),
  };
}
