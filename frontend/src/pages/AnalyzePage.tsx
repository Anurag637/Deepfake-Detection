import { useEffect, useRef, useState } from "react";
import {
  AudioLines,
  Film,
  Image as ImageIcon,
  Layers,
  Loader2,
  ScanSearch,
  Sparkles,
  Upload,
} from "lucide-react";
import { api } from "../lib/api";
import type { AnalysisResponse, BatchAnalysisResponse, JobStatus } from "../types/api";
import { AnalysisReportView } from "../components/AnalysisReportView";
import { Dropzone } from "../components/Dropzone";
import { VerdictBadge } from "../components/VerdictBadge";

type Mode = "image" | "video" | "audio" | "batch";

const MODES: Array<{ id: Mode; label: string; icon: typeof ImageIcon; accept: string; hint: string }> = [
  {
    id: "image",
    label: "Image",
    icon: ImageIcon,
    accept: "image/jpeg,image/png,image/webp,image/bmp",
    hint: "JPG, PNG, WEBP, or BMP (max 25 MB). Paste with Ctrl+V also supported.",
  },
  {
    id: "video",
    label: "Video",
    icon: Film,
    accept: "video/mp4,video/webm,video/quicktime,video/x-msvideo,video/x-matroska",
    hint: "MP4, WEBM, MOV, AVI, MKV (max 200 MB). Extracts frames + audio track.",
  },
  {
    id: "audio",
    label: "Audio",
    icon: AudioLines,
    accept: "audio/wav,audio/mpeg,audio/flac,audio/mp4,audio/ogg,audio/aac,audio/opus",
    hint: "WAV, MP3, FLAC, M4A, OGG, AAC, OPUS (max 50 MB). Resampled to 16 kHz mono.",
  },
  {
    id: "batch",
    label: "Batch",
    icon: Layers,
    accept: "image/*,audio/*",
    hint: "Up to 12 images or audio clips scanned in one forensic session.",
  },
];

export function AnalyzePage({ onAnalyzed }: { onAnalyzed?: () => void }) {
  const [mode, setMode] = useState<Mode>("image");
  const [files, setFiles] = useState<File[]>([]);
  const [running, setRunning] = useState(false);
  const [job, setJob] = useState<JobStatus | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<AnalysisResponse | null>(null);
  const [batchResult, setBatchResult] = useState<BatchAnalysisResponse | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  const activeCfg = MODES.find((m) => m.id === mode)!;

  // Support Ctrl+V clipboard image paste on Image tab
  useEffect(() => {
    const onPaste = (e: ClipboardEvent) => {
      if (mode !== "image" || running) return;
      const items = e.clipboardData?.items;
      if (!items) return;
      for (const item of items) {
        if (item.type.startsWith("image/")) {
          const blob = item.getAsFile();
          if (blob) {
            setFiles([new File([blob], `clipboard-${Date.now()}.png`, { type: blob.type })]);
            setError(null);
            break;
          }
        }
      }
    };
    window.addEventListener("paste", onPaste);
    return () => window.removeEventListener("paste", onPaste);
  }, [mode, running]);

  useEffect(() => () => abortRef.current?.abort(), []);

  const switchMode = (next: Mode) => {
    if (running) return;
    setMode(next);
    setFiles([]);
    setError(null);
    setBatchResult(null);
  };

  const runAnalysis = async () => {
    if (files.length === 0) return;
    setRunning(true);
    setError(null);
    setJob(null);
    setResult(null);
    setBatchResult(null);
    const ac = new AbortController();
    abortRef.current = ac;

    try {
      if (mode === "image") {
        const res = await api.analyzeImage(files[0]);
        setResult(res);
      } else if (mode === "video") {
        const started = await api.startVideoJob(files[0]);
        setJob(started);
        const res = await api.pollJob(started.job_id, (j) => setJob(j), ac.signal);
        setResult(res);
      } else if (mode === "audio") {
        const started = await api.startAudioJob(files[0]);
        setJob(started);
        const res = await api.pollJob(started.job_id, (j) => setJob(j), ac.signal);
        setResult(res);
      } else {
        const batch = await api.analyzeBatch(files);
        setBatchResult(batch);
        if (batch.results.length > 0) setResult(batch.results[0]);
      }
      onAnalyzed?.();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Analysis failed.");
    } finally {
      setRunning(false);
      setJob(null);
    }
  };

  return (
    <div className="space-y-6">
      {/* Header Banner */}
      <header className="surface-card forensic-grid-bg overflow-hidden p-5 sm:p-6">
        <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <p className="inline-flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider" style={{ color: "var(--accent)" }}>
              <Sparkles size={13} aria-hidden="true" />
              Multimodal Forensics Workbench
            </p>
            <h1 id="main-heading" tabIndex={-1} className="mt-1 text-2xl font-bold sm:text-3xl">
              Inspect Media Authenticity
            </h1>
            <p className="mt-1 max-w-2xl text-sm" style={{ color: "var(--text-secondary)" }}>
              Ensemble scoring across CVPR 2025 CommunityForensics ViT, SigLIP-512, ViT-v2, Swin-SDXL, and Wav2Vec2 — paired with saliency heatmaps, ELA, 2D FFT spectrum, noise residuals, and metadata checks.
            </p>
          </div>
        </div>

        {/* Modality Tabs */}
        <div
          role="tablist"
          aria-label="Media analysis mode"
          className="mt-5 flex overflow-x-auto border-b"
          style={{ borderColor: "var(--border-subtle)" }}
        >
          {MODES.map((m, idx) => {
            const Icon = m.icon;
            const selected = mode === m.id;
            return (
              <button
                key={m.id}
                type="button"
                role="tab"
                id={`mode-tab-${m.id}`}
                aria-selected={selected}
                tabIndex={selected ? 0 : -1}
                className="tab-btn"
                onClick={() => switchMode(m.id)}
                onKeyDown={(e) => {
                  if (e.key === "ArrowRight") {
                    e.preventDefault();
                    switchMode(MODES[(idx + 1) % MODES.length].id);
                  } else if (e.key === "ArrowLeft") {
                    e.preventDefault();
                    switchMode(MODES[(idx - 1 + MODES.length) % MODES.length].id);
                  }
                }}
              >
                <Icon size={15} aria-hidden="true" />
                <span>{m.label}</span>
              </button>
            );
          })}
        </div>

        {/* Uploader + CTA */}
        <div className="mt-5 space-y-4">
          <Dropzone
            accept={activeCfg.accept}
            multiple={mode === "batch"}
            label={
              mode === "batch"
                ? "Drop up to 12 images or audio clips here"
                : `Drop a ${activeCfg.label.toLowerCase()} file to run forensic inspection`
            }
            hint={activeCfg.hint}
            files={files}
            disabled={running}
            onFilesSelected={(next) => {
              setFiles(next);
              setError(null);
            }}
            onClear={() => setFiles([])}
          />

          <div className="flex flex-wrap items-center justify-between gap-3">
            <p className="text-xs" style={{ color: "var(--text-muted)" }}>
              First scan on a fresh machine downloads pretrained Hugging Face weights into the local cache.
            </p>
            <button
              type="button"
              onClick={runAnalysis}
              disabled={files.length === 0 || running}
              className="btn-primary min-w-[175px]"
            >
              {running ? (
                <>
                  <Loader2 size={16} className="animate-spin" aria-hidden="true" />
                  <span>Analyzing…</span>
                </>
              ) : (
                <>
                  <ScanSearch size={16} aria-hidden="true" />
                  <span>Run Forensics</span>
                </>
              )}
            </button>
          </div>

          {/* Native Progress Bar for Live Processing */}
          {running && (
            <div className="surface-subtle space-y-2 p-4" role="status" aria-live="polite">
              <div className="flex items-center justify-between gap-2 text-xs">
                <span className="font-semibold">
                  {job ? job.stage : "Running neural ensemble & classical forensics…"}
                </span>
                <span className="font-mono" style={{ color: "var(--accent)" }}>
                  {job ? `${job.progress.toFixed(0)}%` : "Working"}
                </span>
              </div>
              <progress
                className="vl-progress"
                aria-label="Analysis progress"
                {...(job ? { value: job.progress, max: 100 } : {})}
              />
            </div>
          )}

          {error && (
            <div
              role="alert"
              className="rounded-lg border px-4 py-3 text-sm"
              style={{
                borderColor: "var(--tone-danger)",
                background: "var(--tone-danger-soft)",
                color: "var(--tone-danger)",
              }}
            >
              <strong>Analysis error:</strong> {error}
            </div>
          )}
        </div>
      </header>

      {/* Batch Summary Strip */}
      {batchResult && (
        <section className="surface-card p-5" aria-label="Batch summary">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h2 className="text-base font-semibold">
              Batch Results ({batchResult.succeeded}/{batchResult.total} succeeded)
            </h2>
            {batchResult.failed > 0 && (
              <span className="badge-base badge-danger">{batchResult.failed} failed</span>
            )}
          </div>
          <div className="mt-3 grid gap-2.5 sm:grid-cols-2 lg:grid-cols-3">
            {batchResult.results.map((item) => {
              const active = result?.id === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => setResult(item)}
                  className="surface-subtle flex items-center gap-3 p-2.5 text-start transition-colors"
                  style={active ? { borderColor: "var(--accent)", borderWidth: "2px" } : undefined}
                >
                  {item.thumbnail_url && (
                    <img
                      src={item.thumbnail_url}
                      alt=""
                      className="h-12 w-12 shrink-0 rounded-md object-cover"
                    />
                  )}
                  <div className="min-w-0 flex-1">
                    <p className="truncate text-xs font-semibold">{item.filename}</p>
                    <div className="mt-1 flex items-center gap-2">
                      <VerdictBadge verdict={item.verdict} />
                      <span className="font-mono text-[11px]" style={{ color: "var(--text-muted)" }}>
                        {(item.fake_probability * 100).toFixed(0)}%
                      </span>
                    </div>
                  </div>
                </button>
              );
            })}
          </div>
        </section>
      )}

      {/* Active Dossier */}
      {result ? (
        <AnalysisReportView analysis={result} />
      ) : (
        !running && (
          <section className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4" aria-label="Forensic capabilities">
            {[
              {
                icon: ScanSearch,
                title: "4-Model Vision Ensemble",
                body: "CommunityForensics ViT-S (CVPR '25), SigLIP-512, ViT-v2, and Swin-SDXL fused with consensus scoring.",
              },
              {
                icon: Layers,
                title: "Signal Forensics & Maps",
                body: "Gradient×Input saliency heatmaps, JPEG Error Level Analysis, 2D FFT spectrum, and residual noise inspection.",
              },
              {
                icon: Film,
                title: "Temporal Video + Audio",
                body: "Adaptive keyframe sampling, per-face re-scoring, flicker index, and embedded voice track Wav2Vec2 check.",
              },
              {
                icon: Upload,
                title: "Chain of Custody Export",
                body: "SHA-256 evidence digest, SQLite case history, and one-click ReportLab PDF & JSON dossier exports.",
              },
            ].map((card) => {
              const Icon = card.icon;
              return (
                <div key={card.title} className="surface-card p-4">
                  <span
                    className="flex h-9 w-9 items-center justify-center rounded-lg"
                    style={{ background: "var(--accent-soft)", color: "var(--accent)" }}
                    aria-hidden="true"
                  >
                    <Icon size={18} />
                  </span>
                  <h2 className="mt-3 text-sm font-semibold">{card.title}</h2>
                  <p className="mt-1 text-xs leading-relaxed" style={{ color: "var(--text-muted)" }}>
                    {card.body}
                  </p>
                </div>
              );
            })}
          </section>
        )
      )}
    </div>
  );
}
