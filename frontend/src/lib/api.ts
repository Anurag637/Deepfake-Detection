import type {
  AnalysisResponse,
  AnalyticsOverviewResponse,
  ApiKeyCreatedResponse,
  ApiKeyResponse,
  AuthResponse,
  BatchAnalysisResponse,
  HealthResponse,
  HistoryListResponse,
  HistoryStats,
  JobStatus,
  ModelInfoResponse,
  PlanType,
  SettingsPayload,
  UserProfile,
} from "../types/api";
import {
  IS_HF_SPACE_MODE,
  getCachedPdfUrl,
  getHfSettings,
  hfAnalyticsOverview,
  hfAnalyzeImage,
  hfDeleteHistoryItem,
  hfGetHistoryItem,
  hfGetJob,
  hfHealth,
  hfHistoryStats,
  hfListHistory,
  hfListModels,
  hfStartAudioJob,
  hfStartVideoJob,
  hfUpdateHistoryItem,
  saveHfSettings,
} from "./hfAdapter";

export { IS_HF_SPACE_MODE, HF_SPACE_URL, resolveHfPdfUrl } from "./hfAdapter";

const BASE = "/api";
const TOKEN_KEY = "vl_access_token";

export function getAuthToken(): string | null {
  try {
    return window.localStorage.getItem(TOKEN_KEY);
  } catch {
    return null;
  }
}

export function setAuthToken(token: string | null): void {
  try {
    if (token) window.localStorage.setItem(TOKEN_KEY, token);
    else window.localStorage.removeItem(TOKEN_KEY);
  } catch {
    // Ignore storage errors in private mode
  }
}

async function parseError(res: Response): Promise<string> {
  try {
    const data = await res.json();
    if (typeof data?.detail === "string") return data.detail;
    return JSON.stringify(data);
  } catch {
    return `${res.status} ${res.statusText}`;
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const token = getAuthToken();
  const headers = new Headers(init?.headers || {});
  if (token && !headers.has("Authorization")) {
    headers.set("Authorization", `Bearer ${token}`);
  }
  const res = await fetch(`${BASE}${path}`, {
    ...init,
    headers,
    credentials: "include",
  });
  if (!res.ok) {
    throw new Error(await parseError(res));
  }
  return res.json() as Promise<T>;
}

const SERVER_ONLY_MSG =
  "Accounts, API keys, and billing quotas require the self-hosted FastAPI backend.";

export const api = {
  health: (): Promise<HealthResponse> =>
    IS_HF_SPACE_MODE ? hfHealth() : request<HealthResponse>("/health"),

  // Auth & SaaS Workspace (FastAPI mode only)
  register: async (body: { email: string; full_name: string; password: string }) => {
    if (IS_HF_SPACE_MODE) throw new Error(SERVER_ONLY_MSG);
    const res = await request<AuthResponse>("/auth/register", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    setAuthToken(res.access_token);
    return res;
  },
  login: async (body: { email: string; password: string }) => {
    if (IS_HF_SPACE_MODE) throw new Error(SERVER_ONLY_MSG);
    const res = await request<AuthResponse>("/auth/login", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    setAuthToken(res.access_token);
    return res;
  },
  demoLogin: async () => {
    if (IS_HF_SPACE_MODE) throw new Error(SERVER_ONLY_MSG);
    const res = await request<AuthResponse>("/auth/demo", { method: "POST" });
    setAuthToken(res.access_token);
    return res;
  },
  logout: async () => {
    if (IS_HF_SPACE_MODE) {
      setAuthToken(null);
      return;
    }
    try {
      await request<{ ok: boolean }>("/auth/logout", { method: "POST" });
    } finally {
      setAuthToken(null);
    }
  },
  me: async (): Promise<UserProfile> => {
    if (IS_HF_SPACE_MODE) throw new Error("Guest mode");
    return request<UserProfile>("/auth/me");
  },
  updateProfile: (body: { full_name?: string; current_password?: string; new_password?: string }) => {
    if (IS_HF_SPACE_MODE) return Promise.reject(new Error(SERVER_ONLY_MSG));
    return request<UserProfile>("/auth/me", {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
  },
  switchPlan: (plan: PlanType) => {
    if (IS_HF_SPACE_MODE) return Promise.reject(new Error(SERVER_ONLY_MSG));
    return request<UserProfile>("/auth/plan", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ plan }),
    });
  },

  // API Keys
  listApiKeys: () =>
    IS_HF_SPACE_MODE ? Promise.resolve([] as ApiKeyResponse[]) : request<ApiKeyResponse[]>("/keys"),
  createApiKey: (name: string) => {
    if (IS_HF_SPACE_MODE) return Promise.reject(new Error(SERVER_ONLY_MSG));
    return request<ApiKeyCreatedResponse>("/keys", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name }),
    });
  },
  revokeApiKey: (id: string) => {
    if (IS_HF_SPACE_MODE) return Promise.reject(new Error(SERVER_ONLY_MSG));
    return request<{ revoked: boolean; id: string }>(`/keys/${encodeURIComponent(id)}`, {
      method: "DELETE",
    });
  },

  // Analytics
  analyticsOverview: (days = 14): Promise<AnalyticsOverviewResponse> =>
    IS_HF_SPACE_MODE
      ? hfAnalyticsOverview(days)
      : request<AnalyticsOverviewResponse>(`/analytics/overview?days=${days}`),

  // Models & Settings
  listModels: (): Promise<ModelInfoResponse[]> =>
    IS_HF_SPACE_MODE ? hfListModels() : request<ModelInfoResponse[]>("/models"),
  loadModel: (key: string) =>
    request<ModelInfoResponse>(`/models/${encodeURIComponent(key)}/load`, { method: "POST" }),
  unloadModel: (key: string) =>
    request<{ model_key: string; unloaded: boolean }>(
      `/models/${encodeURIComponent(key)}/unload`,
      { method: "POST" }
    ),

  getSettings: (): Promise<SettingsPayload> =>
    IS_HF_SPACE_MODE ? Promise.resolve(getHfSettings()) : request<SettingsPayload>("/settings"),
  saveSettings: (payload: SettingsPayload): Promise<SettingsPayload> =>
    IS_HF_SPACE_MODE
      ? Promise.resolve(saveHfSettings(payload))
      : request<SettingsPayload>("/settings", {
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        }),
  resetSettings: (): Promise<SettingsPayload> => {
    if (IS_HF_SPACE_MODE) {
      window.localStorage.removeItem("vl_hf_pipeline_settings_v1");
      return Promise.resolve(getHfSettings());
    }
    return request<SettingsPayload>("/settings/reset", { method: "POST" });
  },

  // Analysis
  analyzeImage: (file: File): Promise<AnalysisResponse> => {
    if (IS_HF_SPACE_MODE) return hfAnalyzeImage(file, file.name, true);
    const fd = new FormData();
    fd.append("file", file);
    return request<AnalysisResponse>("/analyze/image", { method: "POST", body: fd });
  },
  analyzeFrame: (blob: Blob, persist = false): Promise<AnalysisResponse> => {
    if (IS_HF_SPACE_MODE) return hfAnalyzeImage(blob, "webcam-frame.jpg", persist);
    const fd = new FormData();
    fd.append("file", blob, "webcam-frame.jpg");
    return request<AnalysisResponse>(`/analyze/frame?persist=${persist}`, {
      method: "POST",
      body: fd,
    });
  },
  analyzeBatch: (files: File[]) => {
    const fd = new FormData();
    files.forEach((f) => fd.append("files", f));
    return request<BatchAnalysisResponse>("/analyze/batch", { method: "POST", body: fd });
  },
  startVideoJob: (file: File): Promise<JobStatus> => {
    if (IS_HF_SPACE_MODE) return Promise.resolve(hfStartVideoJob(file));
    const fd = new FormData();
    fd.append("file", file);
    return request<JobStatus>("/analyze/video", { method: "POST", body: fd });
  },
  startAudioJob: (file: File): Promise<JobStatus> => {
    if (IS_HF_SPACE_MODE) return Promise.resolve(hfStartAudioJob(file));
    const fd = new FormData();
    fd.append("file", file);
    return request<JobStatus>("/analyze/audio", { method: "POST", body: fd });
  },
  getJob: (jobId: string): Promise<JobStatus> =>
    IS_HF_SPACE_MODE ? Promise.resolve(hfGetJob(jobId)) : request<JobStatus>(`/jobs/${encodeURIComponent(jobId)}`),

  async pollJob(
    jobId: string,
    onProgress: (job: JobStatus) => void,
    signal?: AbortSignal
  ): Promise<AnalysisResponse> {
    while (true) {
      if (signal?.aborted) throw new Error("Polling cancelled.");
      const job = await api.getJob(jobId);
      onProgress(job);
      if (job.status === "completed" && job.result) return job.result;
      if (job.status === "failed") throw new Error(job.error || "Analysis job failed.");
      await new Promise((r) => setTimeout(r, 650));
    }
  },

  // History
  listHistory: (params: {
    q?: string;
    media_type?: string;
    verdict?: string;
    starred_only?: boolean;
    sort_by?: string;
    sort_dir?: string;
    page?: number;
    page_size?: number;
  }): Promise<HistoryListResponse> => {
    if (IS_HF_SPACE_MODE) return hfListHistory(params);
    const sp = new URLSearchParams();
    Object.entries(params).forEach(([k, v]) => {
      if (v !== undefined && v !== "" && v !== false) sp.set(k, String(v));
    });
    return request<HistoryListResponse>(`/history?${sp.toString()}`);
  },
  historyStats: (): Promise<HistoryStats> =>
    IS_HF_SPACE_MODE ? hfHistoryStats() : request<HistoryStats>("/history/stats"),
  getHistoryItem: (id: string): Promise<AnalysisResponse> =>
    IS_HF_SPACE_MODE ? hfGetHistoryItem(id) : request<AnalysisResponse>(`/history/${encodeURIComponent(id)}`),
  updateHistoryItem: (id: string, body: { is_starred?: boolean; notes?: string }): Promise<AnalysisResponse> =>
    IS_HF_SPACE_MODE
      ? hfUpdateHistoryItem(id, body)
      : request<AnalysisResponse>(`/history/${encodeURIComponent(id)}`, {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        }),
  deleteHistoryItem: (id: string) =>
    IS_HF_SPACE_MODE
      ? hfDeleteHistoryItem(id)
      : request<{ deleted: boolean; id: string }>(`/history/${encodeURIComponent(id)}`, {
          method: "DELETE",
        }),

  pdfUrl: (id: string) =>
    IS_HF_SPACE_MODE
      ? (getCachedPdfUrl(id) ?? "#")
      : `${BASE}/history/${encodeURIComponent(id)}/report.pdf`,
  jsonUrl: (id: string) => `${BASE}/history/${encodeURIComponent(id)}/report.json`,
};
