import { useEffect, useMemo, useRef, useState } from "react";
import { AlertTriangle, ChevronDown } from "lucide-react";
import { IS_HF_SPACE_MODE, api } from "../../lib/api";
import { getHfUserToken, setHfUserToken } from "../../lib/hfAdapter";
import {
  AUDIO_ACCEPT,
  BACKEND_DEFAULTS,
  IMAGE_ACCEPT,
  VIDEO_ACCEPT,
} from "../../lib/constants";
import { Link, useRouter } from "../../lib/router";
import { storeSessionMediaUrl } from "../../lib/sessionMedia";
import type { JobStatus, SettingsPayload, UserProfile } from "../../types/api";
import {
  Button,
  Checkbox,
  ErrorState,
  FileDropzone,
  Input,
  Progress,
  Tabs,
  useToast,
} from "../../components/ui";

type Mode = "image" | "video" | "audio";

const MODE_CONFIG: Record<
  Mode,
  { label: string; accept: string; maxMb: number; formats: string }
> = {
  image: {
    label: "Image",
    accept: IMAGE_ACCEPT,
    maxMb: BACKEND_DEFAULTS.maxImageMb,
    formats: BACKEND_DEFAULTS.allowedImageExtensions.join(", "),
  },
  video: {
    label: "Video",
    accept: VIDEO_ACCEPT,
    maxMb: BACKEND_DEFAULTS.maxVideoMb,
    formats: BACKEND_DEFAULTS.allowedVideoExtensions.join(", "),
  },
  audio: {
    label: "Audio",
    accept: AUDIO_ACCEPT,
    maxMb: BACKEND_DEFAULTS.maxAudioMb,
    formats: BACKEND_DEFAULTS.allowedAudioExtensions.join(", "),
  },
};

export function AnalyzePage({
  user,
  onAnalyzed,
}: {
  user: UserProfile | null;
  onAnalyzed: () => void;
}) {
  const { navigate } = useRouter();
  const { toast } = useToast();
  const [mode, setMode] = useState<Mode>("image");
  const [files, setFiles] = useState<File[]>([]);
  const [running, setRunning] = useState(false);
  const [job, setJob] = useState<JobStatus | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [settings, setSettings] = useState<SettingsPayload | null>(null);
  const [savingOpts, setSavingOpts] = useState(false);
  const [hfToken, setHfToken] = useState(() => (IS_HF_SPACE_MODE ? getHfUserToken() : ""));
  const abortRef = useRef<AbortController | null>(null);

  const cfg = MODE_CONFIG[mode];
  const quotaRemaining = user
    ? Math.max(0, user.monthly_scan_quota - user.scans_this_month)
    : null;
  const quotaBlocked = user ? quotaRemaining === 0 : false;

  // Create local preview URL for selected file
  const previewUrl = useMemo(() => {
    if (files.length === 0) return null;
    return URL.createObjectURL(files[0]);
  }, [files]);

  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
    };
  }, [previewUrl]);

  useEffect(() => {
    api.getSettings().then(setSettings).catch(() => {});
    return () => abortRef.current?.abort();
  }, []);

  // Support Ctrl+V image paste on Image tab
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

  const switchMode = (next: string) => {
    if (running) return;
    setMode(next as Mode);
    setFiles([]);
    setError(null);
  };

  const updateSettings = async (patch: Partial<SettingsPayload>) => {
    if (!settings) return;
    const next = { ...settings, ...patch };
    setSettings(next);
    setSavingOpts(true);
    try {
      const saved = await api.saveSettings(next);
      setSettings(saved);
      toast("Analysis options saved.", "real");
    } catch (err) {
      toast(err instanceof Error ? err.message : "Could not save options.", "fake");
    } finally {
      setSavingOpts(false);
    }
  };

  const handleAnalyze = async () => {
    if (files.length === 0 || quotaBlocked) return;
    const file = files[0];
    if (file.size > cfg.maxMb * 1024 * 1024) {
      setError(`File exceeds the ${cfg.maxMb} MB limit for ${cfg.label.toLowerCase()} uploads.`);
      return;
    }

    setRunning(true);
    setError(null);
    setJob(null);
    const ac = new AbortController();
    abortRef.current = ac;

    try {
      if (mode === "image") {
        const res = await api.analyzeImage(file);
        onAnalyzed();
        navigate(`/app/results/${encodeURIComponent(res.id)}`);
      } else if (mode === "video") {
        const started = await api.startVideoJob(file);
        setJob(started);
        const res = await api.pollJob(started.job_id, (j) => setJob(j), ac.signal);
        storeSessionMediaUrl(res.id, URL.createObjectURL(file));
        onAnalyzed();
        navigate(`/app/results/${encodeURIComponent(res.id)}`);
      } else {
        const started = await api.startAudioJob(file);
        setJob(started);
        const res = await api.pollJob(started.job_id, (j) => setJob(j), ac.signal);
        storeSessionMediaUrl(res.id, URL.createObjectURL(file));
        onAnalyzed();
        navigate(`/app/results/${encodeURIComponent(res.id)}`);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Analysis failed.");
      setRunning(false);
      setJob(null);
    }
  };

  const previewNode =
    files.length > 0 && previewUrl ? (
      <div
        className="vl-stage mx-auto flex w-fit max-w-full items-center justify-center overflow-hidden p-2"
        style={{ maxBlockSize: "340px" }}
      >
        {mode === "image" && (
          <img
            src={previewUrl}
            alt="Selected image preview"
            className="block max-h-[320px] max-w-full rounded-[4px] object-contain"
          />
        )}
        {mode === "video" && (
          <video
            src={previewUrl}
            controls
            playsInline
            className="block max-h-[320px] max-w-full rounded-[4px]"
          />
        )}
        {mode === "audio" && (
          <audio src={previewUrl} controls className="w-full min-w-[280px] max-w-lg py-6" />
        )}
      </div>
    ) : null;

  return (
    <div className="mx-auto max-w-3xl space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <p className="text-[15px] vl-muted">
          Choose a media type, preview your file, and run the analysis pipeline.
        </p>
        {user && quotaRemaining !== null && (
          <span className="vl-tabular text-[13px] vl-muted">
            {quotaRemaining.toLocaleString()} of {user.monthly_scan_quota.toLocaleString()} scans remaining this month
          </span>
        )}
      </div>

      {quotaBlocked && (
        <div
          role="alert"
          className="flex flex-wrap items-start justify-between gap-3 rounded-[6px] border px-4 py-3 text-[14px]"
          style={{ borderColor: "var(--fake)", background: "var(--fake-tint)" }}
        >
          <div className="flex items-start gap-2">
            <AlertTriangle size={16} className="mt-0.5 shrink-0" style={{ color: "var(--fake)" }} aria-hidden="true" />
            <span>
              Monthly quota reached ({user?.scans_this_month}/{user?.monthly_scan_quota}). Switch your sandbox plan to continue analyzing files.
            </span>
          </div>
          <Link to="/app/usage" className="vl-btn vl-btn-secondary vl-btn-sm">
            Usage and plan
          </Link>
        </div>
      )}

      <div className="vl-panel p-5 space-y-5">
        <Tabs
          label="Media type"
          value={mode}
          onChange={switchMode}
          items={[
            { id: "image", label: "Image", disabled: running },
            { id: "video", label: "Video", disabled: running },
            { id: "audio", label: "Audio", disabled: running },
          ]}
        />

        <FileDropzone
          accept={cfg.accept}
          label={`Drop an ${cfg.label.toLowerCase()} file here`}
          hint={`Supported: ${cfg.formats} · Max ${cfg.maxMb} MB${mode === "image" ? " · Paste with Ctrl+V" : ""}`}
          files={files}
          disabled={running || quotaBlocked}
          preview={previewNode}
          onFilesSelected={(next) => {
            setFiles(next);
            setError(null);
          }}
          onClear={() => {
            setFiles([]);
            setError(null);
          }}
        />

        {/* Collapsed advanced options */}
        <div className="vl-accordion">
          <details>
            <summary>
              <ChevronDown size={15} className="vl-acc-chevron" aria-hidden="true" />
              <span className="text-[14px]">Advanced options</span>
            </summary>
            <div className="pb-4 pl-6 space-y-3">
              {settings ? (
                <>
                  <Checkbox
                    label="Generate saliency heatmap (images)"
                    checked={settings.enable_saliency}
                    disabled={savingOpts || running}
                    onChange={(e) => void updateSettings({ enable_saliency: e.target.checked })}
                  />
                  <Checkbox
                    label="Detect and score isolated face crops"
                    checked={settings.analyze_faces}
                    disabled={savingOpts || running}
                    onChange={(e) => void updateSettings({ analyze_faces: e.target.checked })}
                  />
                  <Checkbox
                    label="Analyze embedded audio track in videos"
                    checked={settings.analyze_video_audio}
                    disabled={savingOpts || running}
                    onChange={(e) => void updateSettings({ analyze_video_audio: e.target.checked })}
                  />
                  <div className="max-w-[200px]">
                    <Input
                      label="Max sampled video frames"
                      type="number"
                      min={4}
                      max={80}
                      value={settings.video_max_frames}
                      disabled={savingOpts || running}
                      onChange={(e) => {
                        const val = Number(e.target.value);
                        if (val >= 4 && val <= 80) void updateSettings({ video_max_frames: val });
                      }}
                    />
                  </div>
                  <p className="text-[12px] vl-muted">
                    Model weights and thresholds live in <Link to="/app/settings">Settings</Link>.
                  </p>
                </>
              ) : (
                <p className="text-[13px] vl-muted">Loading workspace options…</p>
              )}
            </div>
          </details>
        </div>

        {/* Real progress stages only */}
        {running && (
          <div
            role="status"
            aria-live="polite"
            className="rounded-[6px] border p-4 space-y-2"
            style={{ borderColor: "var(--border)", background: "var(--bg)" }}
          >
            {job ? (
              <Progress label={job.stage} value={job.progress} max={100} showValue />
            ) : (
              <Progress label="Running vision ensemble and forensic checks on server (synchronous request)" />
            )}
          </div>
        )}

        {error && (
          <div className="space-y-3">
            <ErrorState title="Analysis failed" message={error} />
            {IS_HF_SPACE_MODE && /ZeroGPU|quota|limit/i.test(error) && (
              <div
                className="rounded-[6px] border p-4 space-y-2"
                style={{ borderColor: "var(--border)", background: "var(--bg)" }}
              >
                <p className="text-[14px] font-medium">
                  Need more daily ZeroGPU runs?
                </p>
                <p className="text-[13px] vl-muted">
                  Anonymous visitors share a small daily limit. Paste your own free Hugging Face{" "}
                  <strong>Read</strong> token from{" "}
                  <a
                    href="https://huggingface.co/settings/tokens"
                    target="_blank"
                    rel="noreferrer"
                  >
                    huggingface.co/settings/tokens
                  </a>
                  . It is kept only in this tab&apos;s sessionStorage and sent only to Hugging Face.
                </p>
                <div className="max-w-md">
                  <Input
                    label="Optional Hugging Face Read token"
                    type="password"
                    placeholder="hf_..."
                    value={hfToken}
                    onChange={(e) => {
                      setHfToken(e.target.value);
                      setHfUserToken(e.target.value);
                    }}
                  />
                </div>
              </div>
            )}
          </div>
        )}

        <div className="flex flex-wrap items-center justify-between gap-3">
          <span className="text-[13px] vl-muted">
            Higher risk scores mean more signs of manipulation, never proof.
          </span>
          <Button
            variant="primary"
            size="lg"
            loading={running}
            disabled={files.length === 0 || quotaBlocked}
            onClick={() => void handleAnalyze()}
          >
            {running ? "Analyzing…" : "Analyze file"}
          </Button>
        </div>
      </div>
    </div>
  );
}
