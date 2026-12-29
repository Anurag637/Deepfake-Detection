import { useCallback, useEffect, useState } from "react";
import {
  ArrowLeft,
  ArrowUpDown,
  Download,
  Eye,
  Search,
  Star,
  Trash2,
} from "lucide-react";
import { api } from "../lib/api";
import type { AnalysisResponse, HistoryItemSummary, HistoryStats } from "../types/api";
import { formatBytes, formatRelativeTime } from "../lib/format";
import { AnalysisReportView } from "../components/AnalysisReportView";
import { ConfirmDialog } from "../components/ConfirmDialog";
import { VerdictBadge } from "../components/VerdictBadge";

export function HistoryPage() {
  const [items, setItems] = useState<HistoryItemSummary[]>([]);
  const [total, setTotal] = useState(0);
  const [stats, setStats] = useState<HistoryStats | null>(null);
  const [q, setQ] = useState("");
  const [mediaType, setMediaType] = useState("all");
  const [verdict, setVerdict] = useState("all");
  const [starredOnly, setStarredOnly] = useState(false);
  const [sortBy, setSortBy] = useState("created_at");
  const [sortDir, setSortDir] = useState<"asc" | "desc">("desc");
  const [loading, setLoading] = useState(true);
  const [selected, setSelected] = useState<AnalysisResponse | null>(null);
  const [notesDraft, setNotesDraft] = useState("");
  const [deleteTarget, setDeleteTarget] = useState<HistoryItemSummary | null>(null);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [list, st] = await Promise.all([
        api.listHistory({
          q,
          media_type: mediaType,
          verdict,
          starred_only: starredOnly,
          sort_by: sortBy,
          sort_dir: sortDir,
          page_size: 40,
        }),
        api.historyStats(),
      ]);
      setItems(list.items);
      setTotal(list.total);
      setStats(st);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not load history.");
    } finally {
      setLoading(false);
    }
  }, [q, mediaType, verdict, starredOnly, sortBy, sortDir]);

  useEffect(() => {
    const id = window.setTimeout(() => void load(), 150);
    return () => window.clearTimeout(id);
  }, [load]);

  const openDetail = async (id: string) => {
    try {
      const full = await api.getHistoryItem(id);
      setSelected(full);
      setNotesDraft(full.notes || "");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load case dossier.");
    }
  };

  const toggleStar = async (item: HistoryItemSummary) => {
    try {
      await api.updateHistoryItem(item.id, { is_starred: !item.is_starred });
      await load();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not update bookmark.");
    }
  };

  const confirmDelete = async () => {
    if (!deleteTarget) return;
    try {
      await api.deleteHistoryItem(deleteTarget.id);
      if (selected?.id === deleteTarget.id) setSelected(null);
      await load();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Delete failed.");
    } finally {
      setDeleteTarget(null);
    }
  };

  const toggleSort = (col: string) => {
    if (sortBy === col) {
      setSortDir((d) => (d === "asc" ? "desc" : "asc"));
    } else {
      setSortBy(col);
      setSortDir("desc");
    }
  };

  if (selected) {
    return (
      <div className="space-y-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <button type="button" className="btn-ghost" onClick={() => setSelected(null)}>
            <ArrowLeft size={15} aria-hidden="true" />
            Back to History
          </button>
          <span className="font-mono text-xs" style={{ color: "var(--text-muted)" }}>
            Case ID: {selected.id}
          </span>
        </div>

        <AnalysisReportView analysis={selected} />

        <div className="surface-card space-y-3 p-5">
          <label htmlFor="case-notes" className="text-sm font-semibold">
            Analyst Case Notes
          </label>
          <textarea
            id="case-notes"
            rows={3}
            className="w-full"
            value={notesDraft}
            onChange={(e) => setNotesDraft(e.target.value)}
            placeholder="Record chain-of-custody notes, context, or follow-up observations..."
          />
          <div className="flex justify-end">
            <button
              type="button"
              className="btn-primary"
              onClick={async () => {
                const updated = await api.updateHistoryItem(selected.id, { notes: notesDraft });
                setSelected(updated);
              }}
            >
              Save Notes
            </button>
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className="space-y-6">
      <header>
        <h1 id="main-heading" tabIndex={-1} className="text-2xl font-bold">
          Forensic Case History
        </h1>
        <p className="mt-1 text-sm" style={{ color: "var(--text-secondary)" }}>
          Persistent SQLite archive of all analyzed media, SHA-256 digests, verdicts, and downloadable PDF/JSON reports.
        </p>
      </header>

      {/* KPI Cards */}
      {stats && (
        <section className="grid grid-cols-2 gap-3 lg:grid-cols-4" aria-label="Archive summary metrics">
          {[
            { label: "Total Scans", value: stats.total_scans.toLocaleString() },
            { label: "Flagged Cases", value: stats.flagged_count.toLocaleString() },
            { label: "Avg Fake Prob", value: `${(stats.avg_fake_probability * 100).toFixed(1)}%` },
            { label: "Avg Latency", value: `${Math.round(stats.avg_processing_ms)} ms` },
          ].map((k) => (
            <div key={k.label} className="surface-card p-4">
              <p className="text-xs font-medium" style={{ color: "var(--text-muted)" }}>
                {k.label}
              </p>
              <p className="mt-1 font-mono text-2xl font-bold">{k.value}</p>
            </div>
          ))}
        </section>
      )}

      {/* Search & Filters */}
      <div className="surface-card space-y-4 p-4">
        <div className="flex flex-wrap items-center gap-3">
          <div className="relative min-w-[210px] flex-1">
            <label htmlFor="history-search" className="visually-hidden">
              Search filename, hash, or summary
            </label>
            <Search
              size={15}
              className="pointer-events-none absolute top-1/2 left-3 -translate-y-1/2"
              style={{ color: "var(--text-muted)" }}
              aria-hidden="true"
            />
            <input
              id="history-search"
              type="search"
              className="w-full pl-9"
              placeholder="Search filename or SHA-256..."
              value={q}
              onChange={(e) => setQ(e.target.value)}
            />
          </div>

          <label className="visually-hidden" htmlFor="filter-media">
            Filter by media type
          </label>
          <select id="filter-media" value={mediaType} onChange={(e) => setMediaType(e.target.value)}>
            <option value="all">All Media</option>
            <option value="image">Image</option>
            <option value="video">Video</option>
            <option value="audio">Audio</option>
            <option value="webcam">Webcam</option>
          </select>

          <label className="visually-hidden" htmlFor="filter-verdict">
            Filter by verdict
          </label>
          <select id="filter-verdict" value={verdict} onChange={(e) => setVerdict(e.target.value)}>
            <option value="all">All Verdicts</option>
            <option value="Authentic">Authentic</option>
            <option value="Inconclusive">Inconclusive</option>
            <option value="Suspicious">Suspicious</option>
            <option value="Likely Manipulated">Likely Manipulated</option>
          </select>

          <button
            type="button"
            aria-pressed={starredOnly}
            onClick={() => setStarredOnly((v) => !v)}
            className={starredOnly ? "btn-primary" : "btn-ghost"}
          >
            <Star size={14} fill={starredOnly ? "currentColor" : "none"} aria-hidden="true" />
            Starred
          </button>
        </div>

        {error && (
          <div role="alert" className="text-sm" style={{ color: "var(--tone-danger)" }}>
            {error}
          </div>
        )}

        {/* Responsive Semantic Table */}
        <div
          tabIndex={0}
          role="region"
          aria-labelledby="history-table-caption"
          className="vl-table-wrapper"
        >
          <table className="vl-table">
            <caption id="history-table-caption" className="visually-hidden">
              Forensic analysis history ({total} records)
            </caption>
            <thead>
              <tr>
                <th scope="col">
                  <button
                    type="button"
                    className="inline-flex items-center gap-1 uppercase"
                    onClick={() => toggleSort("filename")}
                  >
                    Media <ArrowUpDown size={12} aria-hidden="true" />
                  </button>
                </th>
                <th scope="col">Type</th>
                <th scope="col">Verdict</th>
                <th scope="col">
                  <button
                    type="button"
                    className="inline-flex items-center gap-1 uppercase"
                    onClick={() => toggleSort("fake_probability")}
                  >
                    Fake % <ArrowUpDown size={12} aria-hidden="true" />
                  </button>
                </th>
                <th scope="col">Agreement</th>
                <th scope="col">
                  <button
                    type="button"
                    className="inline-flex items-center gap-1 uppercase"
                    onClick={() => toggleSort("created_at")}
                  >
                    Scanned <ArrowUpDown size={12} aria-hidden="true" />
                  </button>
                </th>
                <th scope="col">Actions</th>
              </tr>
            </thead>
            <tbody>
              {loading ? (
                <tr>
                  <td colSpan={7} className="py-10 text-center text-sm" style={{ color: "var(--text-muted)" }}>
                    Loading case archive…
                  </td>
                </tr>
              ) : items.length === 0 ? (
                <tr>
                  <td colSpan={7} className="py-10 text-center text-sm" style={{ color: "var(--text-muted)" }}>
                    No matching analyses found yet. Run your first scan from the Analyze workspace.
                  </td>
                </tr>
              ) : (
                items.map((item) => (
                  <tr key={item.id}>
                    <th scope="row" className="font-normal">
                      <div className="flex items-center gap-3">
                        {item.thumbnail_url ? (
                          <img
                            src={item.thumbnail_url}
                            alt=""
                            className="h-10 w-10 shrink-0 rounded-md object-cover"
                          />
                        ) : (
                          <div
                            className="flex h-10 w-10 shrink-0 items-center justify-center rounded-md font-mono text-[10px]"
                            style={{ background: "var(--bg-subtle)", color: "var(--text-muted)" }}
                          >
                            {item.media_type.slice(0, 3).toUpperCase()}
                          </div>
                        )}
                        <div className="min-w-0">
                          <p className="truncate font-semibold" style={{ maxInlineSize: "15rem" }} title={item.filename}>
                            {item.filename}
                          </p>
                          <p className="font-mono text-[11px]" style={{ color: "var(--text-muted)" }}>
                            {formatBytes(item.file_size_bytes)} · {item.sha256_hash.slice(0, 10)}…
                          </p>
                        </div>
                      </div>
                    </th>
                    <td data-label="Type" className="font-mono text-xs uppercase">
                      {item.media_type}
                    </td>
                    <td data-label="Verdict">
                      <VerdictBadge verdict={item.verdict} />
                    </td>
                    <td data-label="Fake %" className="font-mono font-semibold">
                      {(item.fake_probability * 100).toFixed(1)}%
                    </td>
                    <td data-label="Agreement" className="font-mono text-xs">
                      {(item.agreement_score * 100).toFixed(0)}%
                    </td>
                    <td data-label="Scanned" className="text-xs" style={{ color: "var(--text-muted)" }}>
                      {formatRelativeTime(item.created_at)}
                    </td>
                    <td data-label="Actions">
                      <div className="flex items-center gap-1.5">
                        <button
                          type="button"
                          className="btn-ghost p-1.5"
                          aria-label={`Inspect ${item.filename}`}
                          onClick={() => openDetail(item.id)}
                        >
                          <Eye size={14} aria-hidden="true" />
                        </button>
                        <button
                          type="button"
                          className="btn-ghost p-1.5"
                          aria-label={item.is_starred ? `Unstar ${item.filename}` : `Star ${item.filename}`}
                          aria-pressed={item.is_starred}
                          onClick={() => toggleStar(item)}
                        >
                          <Star
                            size={14}
                            fill={item.is_starred ? "var(--tone-warn)" : "none"}
                            style={item.is_starred ? { color: "var(--tone-warn)" } : undefined}
                            aria-hidden="true"
                          />
                        </button>
                        <a
                          href={api.pdfUrl(item.id)}
                          className="btn-ghost p-1.5"
                          aria-label={`Download PDF report for ${item.filename}`}
                          download
                        >
                          <Download size={14} aria-hidden="true" />
                        </a>
                        <button
                          type="button"
                          className="btn-ghost p-1.5"
                          aria-label={`Delete ${item.filename}`}
                          onClick={() => setDeleteTarget(item)}
                        >
                          <Trash2 size={14} style={{ color: "var(--tone-danger)" }} aria-hidden="true" />
                        </button>
                      </div>
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </div>

      <ConfirmDialog
        open={Boolean(deleteTarget)}
        title="Delete forensic record?"
        description={`This permanently removes "${deleteTarget?.filename ?? ""}" and all generated heatmaps, spectrograms, and metadata artifacts from local storage.`}
        confirmLabel="Delete record"
        onConfirm={confirmDelete}
        onClose={() => setDeleteTarget(null)}
      />
    </div>
  );
}
