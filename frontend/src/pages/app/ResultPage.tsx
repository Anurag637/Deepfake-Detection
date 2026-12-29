import { useEffect, useState } from "react";
import { ArrowLeft, Star, Trash2 } from "lucide-react";
import { IS_HF_SPACE_MODE, api } from "../../lib/api";
import { formatShortDate } from "../../lib/format";
import { Link, useRouter } from "../../lib/router";
import { getSessionMediaUrl } from "../../lib/sessionMedia";
import type { AnalysisResponse } from "../../types/api";
import {
  Button,
  ErrorState,
  Modal,
  Skeleton,
  Textarea,
  useToast,
} from "../../components/ui";
import { AudioEvidenceViewer } from "../../components/forensics/AudioEvidenceViewer";
import { EvidenceDetailsTabs } from "../../components/forensics/EvidenceDetailsTabs";
import { ImageEvidenceViewer } from "../../components/forensics/ImageEvidenceViewer";
import { VerdictPanel } from "../../components/forensics/VerdictPanel";
import { VideoEvidenceViewer } from "../../components/forensics/VideoEvidenceViewer";

export function ResultPage({
  analysisId,
  onDeleted,
}: {
  analysisId: string;
  onDeleted?: () => void;
}) {
  const { navigate } = useRouter();
  const { toast } = useToast();
  const [analysis, setAnalysis] = useState<AnalysisResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [notes, setNotes] = useState("");
  const [savingNotes, setSavingNotes] = useState(false);
  const [confirmDelete, setConfirmDelete] = useState(false);
  const [deleting, setDeleting] = useState(false);

  const load = () => {
    setLoading(true);
    setError(null);
    api
      .getHistoryItem(analysisId)
      .then((res) => {
        setAnalysis(res);
        setNotes(res.notes || "");
      })
      .catch((err) => setError(err instanceof Error ? err.message : "Could not load analysis."))
      .finally(() => setLoading(false));
  };

  useEffect(() => {
    load();
  }, [analysisId]);

  const toggleStar = async () => {
    if (!analysis) return;
    try {
      const updated = await api.updateHistoryItem(analysis.id, { is_starred: !analysis.is_starred });
      setAnalysis(updated);
      toast(updated.is_starred ? "Added to starred cases." : "Removed from starred cases.");
    } catch (err) {
      toast(err instanceof Error ? err.message : "Could not update bookmark.", "fake");
    }
  };

  const saveNotes = async () => {
    if (!analysis) return;
    setSavingNotes(true);
    try {
      const updated = await api.updateHistoryItem(analysis.id, { notes });
      setAnalysis(updated);
      toast("Notes saved.", "real");
    } catch (err) {
      toast(err instanceof Error ? err.message : "Could not save notes.", "fake");
    } finally {
      setSavingNotes(false);
    }
  };

  const handleDelete = async () => {
    if (!analysis) return;
    setDeleting(true);
    try {
      await api.deleteHistoryItem(analysis.id);
      toast("Analysis deleted.", "real");
      onDeleted?.();
      navigate("/app/history");
    } catch (err) {
      toast(err instanceof Error ? err.message : "Could not delete record.", "fake");
      setDeleting(false);
      setConfirmDelete(false);
    }
  };

  if (loading) {
    return (
      <div className="vl-result-grid">
        <div className="vl-result-viewer vl-stage p-4 space-y-3">
          <Skeleton height="36px" width="280px" />
          <Skeleton height="380px" />
        </div>
        <div className="vl-result-verdict vl-panel p-5 space-y-4">
          <Skeleton height="28px" width="120px" />
          <Skeleton height="44px" width="140px" />
          <Skeleton height="16px" />
          <Skeleton height="16px" />
        </div>
      </div>
    );
  }

  if (error || !analysis) {
    return (
      <div className="space-y-4">
        <Link to="/app/history" className="vl-btn vl-btn-quiet">
          <ArrowLeft size={15} aria-hidden="true" />
          Back to history
        </Link>
        <ErrorState
          title="Result unavailable"
          message={
            error ||
            (IS_HF_SPACE_MODE
              ? "Analysis record was not found in this browser."
              : "Analysis record was not found.")
          }
          onRetry={load}
        />
      </div>
    );
  }

  const localUrl = getSessionMediaUrl(analysis.id);

  return (
    <div className="space-y-5">
      {/* Record bar */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="min-w-0 space-y-0.5">
          <div className="flex items-center gap-2">
            <Link to="/app/history" className="vl-btn vl-btn-quiet vl-btn-sm">
              <ArrowLeft size={14} aria-hidden="true" />
              History
            </Link>
            <span className="truncate text-[16px] font-semibold" title={analysis.filename}>
              {analysis.filename}
            </span>
          </div>
          <p className="pl-2 text-[13px] vl-muted">
            {formatShortDate(analysis.created_at)} · {analysis.media_type} ·{" "}
            <span className="vl-tabular">{analysis.processing_ms} ms</span>
          </p>
        </div>

        <div className="flex items-center gap-2">
          <Button
            variant="secondary"
            size="sm"
            aria-pressed={analysis.is_starred}
            onClick={() => void toggleStar()}
          >
            <Star
              size={14}
              fill={analysis.is_starred ? "currentColor" : "none"}
              aria-hidden="true"
            />
            {analysis.is_starred ? "Starred" : "Star"}
          </Button>
          <Button variant="danger" size="sm" onClick={() => setConfirmDelete(true)}>
            <Trash2 size={14} aria-hidden="true" />
            Delete
          </Button>
        </div>
      </div>

      {/* Main layout: mobile = verdict -> viewer -> details; desktop = viewer/details | 360px sticky verdict */}
      <div className="vl-result-grid">
        <div className="vl-result-verdict">
          <VerdictPanel analysis={analysis} />
        </div>

        <div className="vl-result-viewer space-y-5">
          {analysis.temporal && (
            <VideoEvidenceViewer analysis={analysis} localVideoUrl={localUrl} />
          )}
          {(analysis.media_type === "image" || analysis.media_type === "webcam") &&
            analysis.artifacts.original && <ImageEvidenceViewer analysis={analysis} />}
          {analysis.audio_forensics && (
            <AudioEvidenceViewer
              analysis={analysis}
              localAudioUrl={analysis.media_type === "audio" ? localUrl : null}
            />
          )}
        </div>

        <div className="vl-result-details space-y-5">
          <EvidenceDetailsTabs analysis={analysis} />

          <section className="vl-panel p-5 space-y-3" aria-label="Analyst notes">
            <Textarea
              label="Notes"
              value={notes}
              onChange={(e) => setNotes(e.target.value)}
              placeholder="Record observations, context, or follow-up checks."
            />
            <div className="flex justify-end">
              <Button variant="secondary" loading={savingNotes} onClick={() => void saveNotes()}>
                Save notes
              </Button>
            </div>
          </section>
        </div>
      </div>

      <Modal
        open={confirmDelete}
        title="Delete analysis record?"
        description={`This permanently removes "${analysis.filename}" and its generated artifacts from the server.`}
        onClose={() => setConfirmDelete(false)}
        footer={
          <>
            <Button variant="secondary" onClick={() => setConfirmDelete(false)}>
              Cancel
            </Button>
            <Button variant="danger" loading={deleting} onClick={() => void handleDelete()}>
              Delete record
            </Button>
          </>
        }
      />
    </div>
  );
}
