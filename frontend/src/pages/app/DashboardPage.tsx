import { useEffect, useState } from "react";
import { ScanSearch } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { IS_HF_SPACE_MODE, api } from "../../lib/api";
import { formatRelativeTime, verdictMeta } from "../../lib/format";
import { Link, useRouter } from "../../lib/router";
import { useTheme } from "../../lib/theme";
import type { AnalyticsOverviewResponse, HistoryItemSummary } from "../../types/api";
import { Badge, Button, EmptyState, ErrorState, Skeleton, Table } from "../../components/ui";

export function DashboardPage() {
  const { navigate } = useRouter();
  const { resolved } = useTheme();
  const [days, setDays] = useState<7 | 30>(7);
  const [overview, setOverview] = useState<AnalyticsOverviewResponse | null>(null);
  const [recent, setRecent] = useState<HistoryItemSummary[] | null>(null);
  const [error, setError] = useState<string | null>(null);

  const load = () => {
    setError(null);
    Promise.all([
      api.analyticsOverview(days),
      api.listHistory({ page: 1, page_size: 8, sort_by: "created_at", sort_dir: "desc" }),
    ])
      .then(([ov, hist]) => {
        setOverview(ov);
        setRecent(hist.items);
      })
      .catch((err) => setError(err instanceof Error ? err.message : "Could not load dashboard."));
  };

  useEffect(() => {
    load();
  }, [days]);

  const axisColor = resolved === "dark" ? "#9AA8B6" : "#566573";
  const gridColor = resolved === "dark" ? "#2A343F" : "#D9DFE5";
  const lineColor = resolved === "dark" ? "#7C93FF" : "#2447D8";
  const surfaceBg = resolved === "dark" ? "#171E26" : "#FFFFFF";
  const textCol = resolved === "dark" ? "#E8EDF2" : "#16202A";

  if (error) {
    return <ErrorState title="Dashboard unavailable" message={error} onRetry={load} />;
  }

  if (!overview || !recent) {
    return (
      <div className="space-y-6">
        <Skeleton height="64px" />
        <div className="grid gap-6 lg:grid-cols-[1.5fr_1fr]">
          <Skeleton height="280px" />
          <Skeleton height="280px" />
        </div>
        <Skeleton height="240px" />
      </div>
    );
  }

  if (overview.total_scans === 0) {
    return (
      <div className="vl-panel">
        <EmptyState
          icon={<ScanSearch size={32} />}
          title="No analyses yet"
          description="Upload an image, video, or audio clip to generate your first forensic report and populate workspace activity."
          action={
            <Link to="/app/analyze" className="vl-btn vl-btn-primary">
              Analyze your first file
            </Link>
          }
        />
      </div>
    );
  }

  const likelyFakeCount = overview.by_verdict["Likely Manipulated"] ?? 0;
  const uncertainCount =
    (overview.by_verdict["Inconclusive"] ?? 0) + (overview.by_verdict["Suspicious"] ?? 0);
  const quotaLeft = Math.max(0, overview.monthly_scan_quota - overview.scans_this_month);

  const verdictData = [
    {
      name: "Likely fake",
      count: likelyFakeCount,
      color: resolved === "dark" ? "#FF7B80" : "#C0262D",
    },
    {
      name: "Uncertain",
      count: uncertainCount,
      color: resolved === "dark" ? "#E5A84B" : "#9A5B00",
    },
    {
      name: "Likely real",
      count: overview.by_verdict["Authentic"] ?? 0,
      color: resolved === "dark" ? "#4FC08D" : "#17734A",
    },
  ];

  return (
    <div className="space-y-6">
      {/* Compact single stat strip */}
      <section
        aria-label="Summary metrics"
        className="vl-panel grid grid-cols-2 divide-y md:grid-cols-4 md:divide-x md:divide-y-0"
        style={{ borderColor: "var(--border)" }}
      >
        {[
          { label: IS_HF_SPACE_MODE ? "Saved in browser" : "Analyses this month", value: overview.scans_this_month.toLocaleString() },
          { label: "Likely fake", value: likelyFakeCount.toLocaleString() },
          { label: "Uncertain", value: uncertainCount.toLocaleString() },
          { label: IS_HF_SPACE_MODE ? "Backend" : "Quota left", value: IS_HF_SPACE_MODE ? "ZeroGPU" : quotaLeft.toLocaleString() },
        ].map((stat) => (
          <div key={stat.label} className="px-5 py-3.5">
            <p className="text-[13px] vl-muted">{stat.label}</p>
            <p className="vl-tabular mt-0.5 text-[20px] font-semibold">{stat.value}</p>
          </div>
        ))}
      </section>

      {/* Charts */}
      <div className="grid gap-6 lg:grid-cols-[minmax(0,1.5fr)_minmax(0,1fr)]">
        <section className="vl-panel p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h2 className="text-[16px] font-semibold">Analyses over time</h2>
            <div className="flex gap-1" role="group" aria-label="Chart range">
              <Button
                variant={days === 7 ? "primary" : "secondary"}
                size="sm"
                onClick={() => setDays(7)}
              >
                7 days
              </Button>
              <Button
                variant={days === 30 ? "primary" : "secondary"}
                size="sm"
                onClick={() => setDays(30)}
              >
                30 days
              </Button>
            </div>
          </div>

          <div className="h-[240px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={overview.daily_volume} margin={{ top: 8, right: 12, left: -20, bottom: 0 }}>
                <CartesianGrid stroke={gridColor} strokeDasharray="3 3" />
                <XAxis dataKey="date" tick={{ fill: axisColor, fontSize: 12 }} stroke={gridColor} />
                <YAxis allowDecimals={false} tick={{ fill: axisColor, fontSize: 12 }} stroke={gridColor} />
                <Tooltip
                  contentStyle={{
                    background: surfaceBg,
                    border: `1px solid ${gridColor}`,
                    borderRadius: "6px",
                    fontSize: "13px",
                    color: textCol,
                  }}
                />
                <Line
                  type="monotone"
                  dataKey="scans"
                  name="Analyses"
                  stroke={lineColor}
                  strokeWidth={2}
                  dot={false}
                  isAnimationActive={false}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </section>

        <section className="vl-panel p-5 space-y-4">
          <h2 className="text-[16px] font-semibold">Verdict breakdown</h2>
          <div className="h-[240px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={verdictData} margin={{ top: 8, right: 12, left: -20, bottom: 0 }}>
                <CartesianGrid stroke={gridColor} strokeDasharray="3 3" />
                <XAxis dataKey="name" tick={{ fill: axisColor, fontSize: 12 }} stroke={gridColor} />
                <YAxis allowDecimals={false} tick={{ fill: axisColor, fontSize: 12 }} stroke={gridColor} />
                <Tooltip
                  contentStyle={{
                    background: surfaceBg,
                    border: `1px solid ${gridColor}`,
                    borderRadius: "6px",
                    fontSize: "13px",
                    color: textCol,
                  }}
                />
                <Bar dataKey="count" name="Files" radius={[6, 6, 0, 0]} isAnimationActive={false}>
                  {verdictData.map((d) => (
                    <Cell key={d.name} fill={d.color} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </section>
      </div>

      {/* 8 most recent analyses */}
      <section className="space-y-3">
        <div className="flex items-center justify-between gap-2">
          <h2 className="text-[16px] font-semibold">Recent analyses</h2>
          <Link to="/app/history" className="text-[14px]">
            View all
          </Link>
        </div>

        <Table<HistoryItemSummary>
          caption="8 most recent analyses"
          rows={recent}
          rowKey={(r) => r.id}
          onRowClick={(r) => navigate(`/app/results/${encodeURIComponent(r.id)}`)}
          columns={[
            {
              id: "file",
              header: "File",
              isRowHeader: true,
              render: (r) => (
                <div className="flex items-center gap-3 min-w-0">
                  {r.thumbnail_url ? (
                    <img
                      src={r.thumbnail_url}
                      alt=""
                      className="h-9 w-9 shrink-0 rounded-[6px] border object-cover"
                      style={{ borderColor: "var(--border)" }}
                    />
                  ) : (
                    <span
                      className="flex h-9 w-9 shrink-0 items-center justify-center rounded-[6px] border text-[11px] vl-muted"
                      style={{ borderColor: "var(--border)", background: "var(--bg)" }}
                    >
                      {r.media_type}
                    </span>
                  )}
                  <span className="truncate font-medium" style={{ maxInlineSize: "240px" }}>
                    {r.filename}
                  </span>
                </div>
              ),
            },
            {
              id: "type",
              header: "Type",
              render: (r) => <span className="capitalize">{r.media_type}</span>,
            },
            {
              id: "verdict",
              header: "Verdict",
              render: (r) => {
                const vm = verdictMeta(r.verdict);
                return <Badge tone={vm.tone}>{vm.label}</Badge>;
              },
            },
            {
              id: "risk",
              header: "Risk score",
              render: (r) => (
                <span className="vl-tabular font-medium">
                  {(r.fake_probability * 100).toFixed(1)}%
                </span>
              ),
            },
            {
              id: "date",
              header: "Date",
              render: (r) => (
                <span className="vl-muted">{formatRelativeTime(r.created_at)}</span>
              ),
            },
          ]}
        />
      </section>
    </div>
  );
}
