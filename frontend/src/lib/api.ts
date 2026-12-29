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

export const api = {
  health: () => request<HealthResponse>("/health"),

  // Auth & SaaS Workspace
  register: async (body: { email: string; full_name: string; password: string }) => {
    const res = await request<AuthResponse>("/auth/register", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    setAuthToken(res.access_token);
    return res;
  },
  login: async (body: { email: string; password: string }) => {
    const res = await request<AuthResponse>("/auth/login", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    setAuthToken(res.access_token);
    return res;
  },
  demoLogin: async () => {
    const res = await request<AuthResponse>("/auth/demo", { method: "POST" });
    setAuthToken(res.access_token);
    return res;
  },
  logout: async () => {
    try {
      await request<{ ok: boolean }>("/auth/logout", { method: "POST" });
    } finally {
      setAuthToken(null);
    }
  },
  me: () => request<UserProfile>("/auth/me"),
  updateProfile: (body: { full_name?: string; current_password?: string; new_password?: string }) =>
    request<UserProfile>("/auth/me", {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
  switchPlan: (plan: PlanType) =>
    request<UserProfile>("/auth/plan", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ plan }),
    }),

  // API Keys
  listApiKeys: () => request<ApiKeyResponse[]>("/keys"),
  createApiKey: (name: string) =>
    request<ApiKeyCreatedResponse>("/keys", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name }),
    }),
  revokeApiKey: (id: string) =>
    request<{ revoked: boolean; id: string }>(`/keys/${encodeURIComponent(id)}`, {
      method: "DELETE",
    }),

  // Analytics
  analyticsOverview: (days = 14) =>
    request<AnalyticsOverviewResponse>(`/analytics/overview?days=${days}`),

  // Models & Settings
  listModels: () => request<ModelInfoResponse[]>("/models"),
  loadModel: (key: string) =>
    request<ModelInfoResponse>(`/models/${encodeURIComponent(key)}/load`, { method: "POST" }),
  unloadModel: (key: string) =>
    request<{ model_key: string; unloaded: boolean }>(
      `/models/${encodeURIComponent(key)}/unload`,
      { method: "POST" }
    ),

  getSettings: () => request<SettingsPayload>("/settings"),
  saveSettings: (payload: SettingsPayload) =>
    request<SettingsPayload>("/settings", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  resetSettings: () => request<SettingsPayload>("/settings/reset", { method: "POST" }),

  // Analysis
  analyzeImage: (file: File) => {
    const fd = new FormData();
    fd.append("file", file);
    return request<AnalysisResponse>("/analyze/image", { method: "POST", body: fd });
  },
  analyzeFrame: (blob: Blob, persist = false) => {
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
  startVideoJob: (file: File) => {
    const fd = new FormData();
    fd.append("file", file);
    return request<JobStatus>("/analyze/video", { method: "POST", body: fd });
  },
  startAudioJob: (file: File) => {
    const fd = new FormData();
    fd.append("file", file);
    return request<JobStatus>("/analyze/audio", { method: "POST", body: fd });
  },
  getJob: (jobId: string) => request<JobStatus>(`/jobs/${encodeURIComponent(jobId)}`),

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
  }) => {
    const sp = new URLSearchParams();
    Object.entries(params).forEach(([k, v]) => {
      if (v !== undefined && v !== "" && v !== false) sp.set(k, String(v));
    });
    return request<HistoryListResponse>(`/history?${sp.toString()}`);
  },
  historyStats: () => request<HistoryStats>("/history/stats"),
  getHistoryItem: (id: string) => request<AnalysisResponse>(`/history/${encodeURIComponent(id)}`),
  updateHistoryItem: (id: string, body: { is_starred?: boolean; notes?: string }) =>
    request<AnalysisResponse>(`/history/${encodeURIComponent(id)}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
  deleteHistoryItem: (id: string) =>
    request<{ deleted: boolean; id: string }>(`/history/${encodeURIComponent(id)}`, {
      method: "DELETE",
    }),

  pdfUrl: (id: string) => `${BASE}/history/${encodeURIComponent(id)}/report.pdf`,
  jsonUrl: (id: string) => `${BASE}/history/${encodeURIComponent(id)}/report.json`,
};
