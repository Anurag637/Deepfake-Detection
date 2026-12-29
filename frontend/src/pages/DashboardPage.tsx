import { useEffect, useState } from "react";
import {
  Activity,
  ArrowRight,
  Cpu,
  KeyRound,
  ScanSearch,
  ShieldAlert,
  ShieldCheck,
} from "lucide-react";
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api } from "../lib/api";
import type { AnalyticsOverviewResponse, HealthResponse, UserProfile } from "../types/api";
import { formatRelativeTime } from "../lib/format";
import { VerdictBadge } from "../components/VerdictBadge";

interface DashboardPageProps {
  user: UserProfile | null;
  health: HealthResponse | null;
  onNavigate: (route: string) => void;
}

const VERDICT_COLORS: Record<string, string> = {
  Authentic: "#10b981",
  Inconclusive: "#6366f1",
  Suspicious: "#f59e0b",
  "Likely Manipulated": "#ef4444",
};

export function DashboardPage({ user, health, onNavigate }: DashboardPageProps) {
  const [data, setData] = useState<AnalyticsOverviewResponse | null>(null);
  const [days, setDays] = useState(14);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    void (async () => {
      try {
        setData(await api.analyticsOverview(days));
      } catch (err) {
        setError(err instanceof Error ? err.message : "Could not load analytics.");
      }
    })();
  }, [days]);

  const verdictSeries = data
    ? Object.entries(data.by_verdict).map(([name, count]) => ({ name, count }))
    : [];

  const quotaPct = data
    ? Math.min(100, Math.round((data.scans_this_month / Math.max(1, data.monthly_scan_quota)) * 100))
    : 0;

  return (
    <div className="space-y-6">
      <header className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <div className="flex flex-wrap items-center gap-2.5">
            <h1 id="main-heading" tabIndex={-1} className="text-2xl font-bold sm:text-3xl">
              {user ? `Welcome back, ${user.full_name.split(" ")[0]}` : "Workspace Overview"}
            </h1>
            {user && (
              <span className="badge-base badge-info uppercase">{user.plan} Plan</span>
            )}
          </div>
          <p className="mt-1 text-sm" style={{ color: "var(--text-secondary)" }}>
            Live scan telemetry, verdict trends, API usage, and recent forensic cases.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <select
            aria-label="Analytics timeframe"
            value={days}
            onChange={(e) => setDays(Number(e.target.value))}
          >
            <option value={7}>Last 7 days</option>
            <option value={14}>Last 14 days</option>
            <option value={30}>Last 30 days</option>
          </select>
          <button type="button" className="btn-primary" onClick={() => onNavigate("analyze")}>
            <ScanSearch size={15} aria-hidden="true" />
            New Scan
          </button>
        </div>
      </header>

      {error && (
        <div role="alert" className="rounded-lg border px-4 py-3 text-sm" style={{ borderColor: "var(--tone-danger)", color: "var(--tone-danger)", background: "var(--tone-danger-soft)" }}>
          {error}
        </div>
      )}

      {/* KPI Row */}
      <section className="grid grid-cols-2 gap-4 lg:grid-cols-4" aria-label="Workspace KPIs">
        <div className="surface-card p-4">
          <div className="flex items-center justify-between">
            <p className="text-xs font-medium" style={{ color: "var(--text-muted)" }}>
              Scans This Month
            </p>
            <Activity size={15} style={{ color: "var(--accent)" }} aria-hidden="true" />
          </div>
          <p className="mt-2 font-mono text-2xl font-bold">
            {data ? data.scans_this_month : "—"}
            <span className="ml-1 text-xs font-normal" style={{ color: "var(--text-muted)" }}>
              / {data ? data.monthly_scan_quota : 50}
            </span>
          </p>
          <progress
            className="vl-progress mt-2.5"
            aria-label="Monthly quota usage"
            value={quotaPct}
            max={100}
          />
        </div>

        <div className="surface-card p-4">
          <div className="flex items-center justify-between">
            <p className="text-xs font-medium" style={{ color: "var(--text-muted)" }}>
              Flagged Media
            </p>
            <ShieldAlert size={15} style={{ color: "var(--tone-danger)" }} aria-hidden="true" />
          </div>
          <p className="mt-2 font-mono text-2xl font-bold">
            {data ? data.flagged_count : "—"}
          </p>
          <p className="mt-1 text-xs" style={{ color: "var(--text-muted)" }}>
            Suspicious or Likely Manipulated
          </p>
        </div>

        <div className="surface-card p-4">
          <div className="flex items-center justify-between">
            <p className="text-xs font-medium" style={{ color: "var(--text-muted)" }}>
              Avg Authenticity
            </p>
            <ShieldCheck size={15} style={{ color: "var(--tone-safe)" }} aria-hidden="true" />
          </div>
          <p className="mt-2 font-mono text-2xl font-bold">
            {data && data.total_scans > 0 ? `${data.avg_authenticity_score.toFixed(1)}` : "—"}
            <span className="ml-1 text-xs font-normal" style={{ color: "var(--text-muted)" }}>
              / 100
            </span>
          </p>
          <p className="mt-1 text-xs" style={{ color: "var(--text-muted)" }}>
            Avg latency {data ? `${Math.round(data.avg_processing_ms)} ms` : "—"}
          </p>
        </div>

        <div className="surface-card p-4">
          <div className="flex items-center justify-between">
            <p className="text-xs font-medium" style={{ color: "var(--text-muted)" }}>
              Active API Keys
            </p>
            <KeyRound size={15} style={{ color: "var(--accent)" }} aria-hidden="true" />
          </div>
          <p className="mt-2 font-mono text-2xl font-bold">
            {data ? data.active_api_keys : "—"}
          </p>
          <button
            type="button"
            onClick={() => onNavigate("developers")}
            className="mt-1 inline-flex items-center gap-1 text-xs font-medium"
            style={{ color: "var(--accent)", background: "none", border: 0, cursor: "pointer", padding: 0 }}
          >
            Manage keys <ArrowRight size={12} aria-hidden="true" />
          </button>
        </div>
      </section>

      {/* Charts Row */}
      <div className="grid gap-5 lg:grid-cols-[1.5fr_1fr]">
        <section className="surface-card p-5">
          <h2 className="text-base font-semibold">Scan Activity ({days} Days)</h2>
          <p className="text-xs" style={{ color: "var(--text-muted)" }}>
            Total analyzed media vs. flagged synthetic detections per day.
          </p>
          <div className="mt-4 h-[250px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={data?.daily_volume ?? []} margin={{ top: 8, right: 12, left: -16, bottom: 0 }}>
                <defs>
                  <linearGradient id="vlScansGrad" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#38bdf8" stopOpacity={0.35} />
                    <stop offset="95%" stopColor="#38bdf8" stopOpacity={0.02} />
                  </linearGradient>
                  <linearGradient id="vlFlagGrad" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#ef4444" stopOpacity={0.35} />
                    <stop offset="95%" stopColor="#ef4444" stopOpacity={0.02} />
                  </linearGradient>
                </defs>
                <CartesianGrid strokeDasharray="3 3" stroke="var(--border-subtle)" />
                <XAxis dataKey="date" tick={{ fill: "var(--text-muted)", fontSize: 10 }} />
                <YAxis allowDecimals={false} tick={{ fill: "var(--text-muted)", fontSize: 10 }} />
                <Tooltip
                  contentStyle={{
                    background: "var(--bg-surface)",
                    border: "1px solid var(--border-subtle)",
                    borderRadius: "0.6rem",
                    fontSize: "12px",
                  }}
                />
                <Area type="monotone" dataKey="scans" name="Total Scans" stroke="#38bdf8" strokeWidth={2} fill="url(#vlScansGrad)" />
                <Area type="monotone" dataKey="flagged" name="Flagged" stroke="#ef4444" strokeWidth={2} fill="url(#vlFlagGrad)" />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </section>

        <section className="surface-card p-5">
          <h2 className="text-base font-semibold">Verdict Distribution</h2>
          <p className="text-xs" style={{ color: "var(--text-muted)" }}>
            Classification split across all workspace scans.
          </p>
          {verdictSeries.length === 0 ? (
            <div className="flex h-[250px] flex-col items-center justify-center text-center text-xs" style={{ color: "var(--text-muted)" }}>
              No scans recorded yet. Run your first forensic scan to populate live analytics.
            </div>
          ) : (
            <div className="mt-4 h-[250px] w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={verdictSeries} margin={{ top: 8, right: 12, left: -16, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="var(--border-subtle)" />
                  <XAxis dataKey="name" tick={{ fill: "var(--text-muted)", fontSize: 10 }} />
                  <YAxis allowDecimals={false} tick={{ fill: "var(--text-muted)", fontSize: 10 }} />
                  <Tooltip
                    contentStyle={{
                      background: "var(--bg-surface)",
                      border: "1px solid var(--border-subtle)",
                      borderRadius: "0.6rem",
                      fontSize: "12px",
                    }}
                  />
                  <Bar dataKey="count" radius={[6, 6, 0, 0]}>
                    {verdictSeries.map((entry) => (
                      <Cell key={entry.name} fill={VERDICT_COLORS[entry.name] || "#38bdf8"} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          )}
        </section>
      </div>

      {/* Bottom Row: Recent Cases + System Compute */}
      <div className="grid gap-5 lg:grid-cols-[1.5fr_1fr]">
        <section className="surface-card p-5">
          <div className="flex items-center justify-between gap-2">
            <h2 className="text-base font-semibold">Recent Forensic Cases</h2>
            <button
              type="button"
              onClick={() => onNavigate("history")}
              className="text-xs font-medium"
              style={{ color: "var(--accent)", background: "none", border: 0, cursor: "pointer" }}
            >
              View all →
            </button>
          </div>
          {!data || data.recent_cases.length === 0 ? (
            <p className="mt-4 text-xs" style={{ color: "var(--text-muted)" }}>
              No cases yet. Upload an image, video, or audio file in the Analyze workspace.
            </p>
          ) : (
            <ul className="mt-3 space-y-2">
              {data.recent_cases.map((c) => (
                <li key={c.id} className="surface-subtle flex items-center gap-3 p-2.5">
                  {c.thumbnail_url ? (
                    <img src={c.thumbnail_url} alt="" className="h-10 w-10 shrink-0 rounded-md object-cover" />
                  ) : (
                    <span className="flex h-10 w-10 shrink-0 items-center justify-center rounded-md font-mono text-[10px]" style={{ background: "var(--bg-surface)", color: "var(--text-muted)" }}>
                      {c.media_type.slice(0, 3).toUpperCase()}
                    </span>
                  )}
                  <div className="min-w-0 flex-1">
                    <p className="truncate text-xs font-semibold">{c.filename}</p>
                    <p className="font-mono text-[10px]" style={{ color: "var(--text-muted)" }}>
                      {c.media_type.toUpperCase()} · via {c.source} · {formatRelativeTime(c.created_at)}
                    </p>
                  </div>
                  <VerdictBadge verdict={c.verdict} />
                </li>
              ))}
            </ul>
          )}
        </section>

        <section className="surface-card space-y-3 p-5">
          <h2 className="flex items-center gap-2 text-base font-semibold">
            <Cpu size={16} style={{ color: "var(--accent)" }} aria-hidden="true" />
            Inference Engine Status
          </h2>
          <dl className="space-y-2.5 text-xs">
            {[
              ["Status", health ? "Operational" : "Offline"],
              ["Compute Device", health?.gpu_name ? `${health.gpu_name} (${health.gpu_memory_gb} GB)` : health?.device || "—"],
              ["CUDA Acceleration", health?.cuda_available ? "Enabled (fp16)" : "CPU Fallback"],
              ["Warm Models", health ? `${health.loaded_models.length} loaded` : "—"],
              ["Audio/Video Engine", health?.ffmpeg_via_pyav ? "PyAV Embedded" : "—"],
            ].map(([k, v]) => (
              <div key={k} className="flex items-center justify-between gap-2 border-b pb-2" style={{ borderColor: "var(--border-subtle)" }}>
                <dt style={{ color: "var(--text-muted)" }}>{k}</dt>
                <dd className="font-mono font-semibold">{v}</dd>
              </div>
            ))}
          </dl>
          <button type="button" className="btn-ghost w-full justify-center text-xs" onClick={() => onNavigate("models")}>
            Manage Model Registry
          </button>
        </section>
      </div>
    </div>
  );
}
