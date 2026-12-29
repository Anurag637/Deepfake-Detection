import { useCallback, useEffect, useState } from "react";
import { Trash2 } from "lucide-react";
import { IS_HF_SPACE_MODE, api } from "../../lib/api";
import { formatShortDate, verdictMeta } from "../../lib/format";
import { Link, useRouter } from "../../lib/router";
import type { HistoryItemSummary } from "../../types/api";
import {
  Badge,
  Button,
  EmptyState,
  ErrorState,
  Input,
  Modal,
  Select,
  Table,
  useToast,
} from "../../components/ui";

const PAGE_SIZE = 20;

export function HistoryPage() {
  const { search, navigate, setSearchParams } = useRouter();
  const { toast } = useToast();

  const sp = new URLSearchParams(search);
  const q = sp.get("q") || "";
  const mediaType = sp.get("type") || "all";
  const verdict = sp.get("verdict") || "all";
  const sortBy = sp.get("sort") || "created_at";
  const sortDir = (sp.get("dir") === "asc" ? "asc" : "desc") as "asc" | "desc";
  const page = Math.max(1, Number(sp.get("page") || "1"));

  const [searchDraft, setSearchDraft] = useState(q);
  const [items, setItems] = useState<HistoryItemSummary[]>([]);
  const [total, setTotal] = useState(0);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [deleteTarget, setDeleteTarget] = useState<HistoryItemSummary | null>(null);
  const [deleting, setDeleting] = useState(false);

  useEffect(() => {
    setSearchDraft(q);
  }, [q]);

  // Debounce search text into URL
  useEffect(() => {
    const id = window.setTimeout(() => {
      if (searchDraft !== q) {
        setSearchParams({ q: searchDraft || null, page: "1" }, true);
      }
    }, 250);
    return () => window.clearTimeout(id);
  }, [searchDraft, q, setSearchParams]);

  const load = useCallback(() => {
    setLoading(true);
    setError(null);
    api
      .listHistory({
        q,
        media_type: mediaType,
        verdict,
        sort_by: sortBy,
        sort_dir: sortDir,
        page,
        page_size: PAGE_SIZE,
      })
      .then((res) => {
        setItems(res.items);
        setTotal(res.total);
      })
      .catch((err) => setError(err instanceof Error ? err.message : "Could not load history."))
      .finally(() => setLoading(false));
  }, [q, mediaType, verdict, sortBy, sortDir, page]);

  useEffect(() => {
    load();
  }, [load]);

  const handleSort = (col: string) => {
    const apiCol =
      col === "file"
        ? "filename"
        : col === "risk"
          ? "fake_probability"
          : col === "date"
            ? "created_at"
            : col;
    const nextDir = sortBy === apiCol && sortDir === "desc" ? "asc" : "desc";
    setSearchParams({ sort: apiCol, dir: nextDir, page: "1" }, true);
  };

  const confirmDelete = async () => {
    if (!deleteTarget) return;
    setDeleting(true);
    try {
      await api.deleteHistoryItem(deleteTarget.id);
      toast("Analysis record deleted.", "real");
      setDeleteTarget(null);
      load();
    } catch (err) {
      toast(err instanceof Error ? err.message : "Could not delete record.", "fake");
    } finally {
      setDeleting(false);
    }
  };

  return (
    <div className="space-y-4">
      {error && <ErrorState title="Could not load history" message={error} onRetry={load} />}

      <Table<HistoryItemSummary>
        caption="Saved analysis history"
        rows={items}
        rowKey={(r) => r.id}
        loading={loading}
        sortBy={sortBy === "filename" ? "file" : sortBy === "fake_probability" ? "risk" : "date"}
        sortDir={sortDir}
        onSort={handleSort}
        onRowClick={(r) => navigate(`/app/results/${encodeURIComponent(r.id)}`)}
        page={page}
        pageSize={PAGE_SIZE}
        total={total}
        onPageChange={(next) => setSearchParams({ page: String(next) }, false)}
        toolbar={
          <>
            <div className="min-w-[200px] flex-1">
              <Input
                type="search"
                aria-label="Search by filename or SHA-256"
                placeholder="Search filename or SHA-256…"
                value={searchDraft}
                onChange={(e) => setSearchDraft(e.target.value)}
              />
            </div>
            <div className="w-[140px]">
              <Select
                aria-label="Filter by type"
                value={mediaType}
                onChange={(e) =>
                  setSearchParams({ type: e.target.value === "all" ? null : e.target.value, page: "1" })
                }
                options={[
                  { value: "all", label: "All types" },
                  { value: "image", label: "Image" },
                  { value: "video", label: "Video" },
                  { value: "audio", label: "Audio" },
                  { value: "webcam", label: "Live monitor" },
                ]}
              />
            </div>
            <div className="w-[170px]">
              <Select
                aria-label="Filter by verdict"
                value={verdict}
                onChange={(e) =>
                  setSearchParams({ verdict: e.target.value === "all" ? null : e.target.value, page: "1" })
                }
                options={[
                  { value: "all", label: "All verdicts" },
                  { value: "Likely Manipulated", label: "Likely fake" },
                  { value: "Suspicious", label: "Uncertain (elevated)" },
                  { value: "Inconclusive", label: "Uncertain" },
                  { value: "Authentic", label: "Likely real" },
                ]}
              />
            </div>
          </>
        }
        empty={
          <EmptyState
            title="No matching analyses"
            description="Try adjusting your search or filters, or run a new analysis."
            action={
              <Link to="/app/analyze" className="vl-btn vl-btn-primary">
                Analyze a file
              </Link>
            }
          />
        }
        columns={[
          {
            id: "file",
            header: "File",
            isRowHeader: true,
            sortable: true,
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
                <div className="min-w-0">
                  <p className="truncate font-medium" style={{ maxInlineSize: "240px" }}>
                    {r.filename}
                  </p>
                  <p className="vl-mono truncate text-[12px] vl-muted">
                    {r.sha256_hash.slice(0, 12)}…
                  </p>
                </div>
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
            sortable: true,
            render: (r) => (
              <span className="vl-tabular font-medium">
                {(r.fake_probability * 100).toFixed(1)}%
              </span>
            ),
          },
          {
            id: "date",
            header: "Date",
            sortable: true,
            render: (r) => <span className="vl-muted">{formatShortDate(r.created_at)}</span>,
          },
          {
            id: "actions",
            header: "Actions",
            render: (r) => (
              <Button
                variant="quiet"
                size="sm"
                iconOnly
                aria-label={`Delete ${r.filename}`}
                onClick={(e) => {
                  e.stopPropagation();
                  setDeleteTarget(r);
                }}
              >
                <Trash2 size={15} style={{ color: "var(--fake)" }} aria-hidden="true" />
              </Button>
            ),
          },
        ]}
      />

      <p className="text-[12px] vl-muted">
        {IS_HF_SPACE_MODE
          ? "History is stored locally in this browser via IndexedDB (not on the public Space). "
          : "Filters, sort order, and page are stored in the URL. Date-range filtering requires adding date_from/date_to parameters to GET /api/history in the backend."}
      </p>

      <Modal
        open={Boolean(deleteTarget)}
        title="Delete analysis record?"
        description={`This permanently removes "${deleteTarget?.filename ?? ""}" and its generated artifacts from local storage.`}
        onClose={() => setDeleteTarget(null)}
        footer={
          <>
            <Button variant="secondary" onClick={() => setDeleteTarget(null)}>
              Cancel
            </Button>
            <Button variant="danger" loading={deleting} onClick={() => void confirmDelete()}>
              Delete
            </Button>
          </>
        }
      />
    </div>
  );
}
