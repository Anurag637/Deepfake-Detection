import { useEffect, useRef, useState } from "react";
import { Camera, CameraOff, Pause, Play, Save } from "lucide-react";
import {
  Area,
  AreaChart,
  CartesianGrid,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api } from "../lib/api";
import type { AnalysisResponse } from "../types/api";
import { VerdictBadge } from "../components/VerdictBadge";

interface SamplePoint {
  tick: string;
  fakePct: number;
}

export function WebcamPage({ onSaved }: { onSaved?: () => void }) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const timerRef = useRef<number | null>(null);
  const busyRef = useRef(false);

  const [active, setActive] = useState(false);
  const [paused, setPaused] = useState(false);
  const [intervalSec, setIntervalSec] = useState(1.5);
  const [latest, setLatest] = useState<AnalysisResponse | null>(null);
  const [points, setPoints] = useState<SamplePoint[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const [savedNotice, setSavedNotice] = useState<string | null>(null);

  const stopCamera = () => {
    if (timerRef.current !== null) {
      window.clearInterval(timerRef.current);
      timerRef.current = null;
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    setActive(false);
    setPaused(false);
  };

  const startCamera = async () => {
    setError(null);
    setSavedNotice(null);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 960 }, height: { ideal: 540 }, facingMode: "user" },
        audio: false,
      });
      streamRef.current = stream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
      }
      setActive(true);
      setPaused(false);
    } catch (err) {
      setError(
        err instanceof Error
          ? `Camera access unavailable: ${err.message}`
          : "Camera permission denied or no webcam detected."
      );
    }
  };

  const captureAndScore = async (persist = false): Promise<AnalysisResponse | null> => {
    const video = videoRef.current;
    const canvas = canvasRef.current;
    if (!video || !canvas || video.videoWidth === 0 || busyRef.current) return null;
    busyRef.current = true;
    try {
      canvas.width = Math.min(720, video.videoWidth);
      canvas.height = Math.round((video.videoHeight / video.videoWidth) * canvas.width);
      const ctx = canvas.getContext("2d");
      if (!ctx) return null;
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
      const blob = await new Promise<Blob | null>((resolve) =>
        canvas.toBlob(resolve, "image/jpeg", 0.84)
      );
      if (!blob) return null;
      const res = await api.analyzeFrame(blob, persist);
      setLatest(res);
      setPoints((prev) => [
        ...prev.slice(-29),
        {
          tick: new Date().toLocaleTimeString([], { minute: "2-digit", second: "2-digit" }),
          fakePct: Math.round(res.fake_probability * 1000) / 10,
        },
      ]);
      if (persist) {
        onSaved?.();
        setSavedNotice(`Saved snapshot ${res.id.slice(0, 8)} to History.`);
      }
      return res;
    } catch (err) {
      setError(err instanceof Error ? err.message : "Frame scoring failed.");
      return null;
    } finally {
      busyRef.current = false;
    }
  };

  useEffect(() => {
    if (!active || paused) {
      if (timerRef.current !== null) {
        window.clearInterval(timerRef.current);
        timerRef.current = null;
      }
      return;
    }
    void captureAndScore(false);
    timerRef.current = window.setInterval(() => {
      void captureAndScore(false);
    }, intervalSec * 1000);
    return () => {
      if (timerRef.current !== null) {
        window.clearInterval(timerRef.current);
        timerRef.current = null;
      }
    };
  }, [active, paused, intervalSec]);

  useEffect(() => () => stopCamera(), []);

  return (
    <div className="space-y-6">
      <header className="surface-card p-5 sm:p-6">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <h1 id="main-heading" tabIndex={-1} className="text-2xl font-bold">
              Live Webcam Monitor
            </h1>
            <p className="mt-1 text-sm" style={{ color: "var(--text-secondary)" }}>
              Real-time browser frame sampling against the active deepfake vision ensemble with rolling manipulation risk telemetry.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <label htmlFor="cam-interval" className="text-xs font-medium" style={{ color: "var(--text-muted)" }}>
              Interval:
            </label>
            <select
              id="cam-interval"
              value={intervalSec}
              onChange={(e) => setIntervalSec(Number(e.target.value))}
              aria-label="Sampling interval in seconds"
            >
              <option value={1}>1.0s</option>
              <option value={1.5}>1.5s</option>
              <option value={2.5}>2.5s</option>
              <option value={4}>4.0s</option>
            </select>
            {!active ? (
              <button type="button" className="btn-primary" onClick={startCamera}>
                <Camera size={15} aria-hidden="true" />
                Start Camera
              </button>
            ) : (
              <>
                <button type="button" className="btn-ghost" onClick={() => setPaused((p) => !p)}>
                  {paused ? <Play size={15} aria-hidden="true" /> : <Pause size={15} aria-hidden="true" />}
                  {paused ? "Resume" : "Pause"}
                </button>
                <button
                  type="button"
                  className="btn-ghost"
                  disabled={saving}
                  onClick={async () => {
                    setSaving(true);
                    await captureAndScore(true);
                    setSaving(false);
                  }}
                >
                  <Save size={15} aria-hidden="true" />
                  Save Snapshot
                </button>
                <button type="button" className="btn-danger" onClick={stopCamera}>
                  <CameraOff size={15} aria-hidden="true" />
                  Stop
                </button>
              </>
            )}
          </div>
        </div>

        {error && (
          <div
            role="alert"
            className="mt-4 rounded-lg border px-4 py-2.5 text-sm"
            style={{
              borderColor: "var(--tone-danger)",
              background: "var(--tone-danger-soft)",
              color: "var(--tone-danger)",
            }}
          >
            {error}
          </div>
        )}
        {savedNotice && (
          <p className="mt-3 text-xs font-medium" role="status" style={{ color: "var(--tone-safe)" }}>
            {savedNotice}
          </p>
        )}
      </header>

      <div className="grid gap-5 lg:grid-cols-[1.25fr_1fr]">
        <div className="surface-card overflow-hidden p-4">
          <div
            className="relative aspect-video overflow-hidden rounded-xl"
            style={{ background: "#050912" }}
          >
            <video
              ref={videoRef}
              muted
              playsInline
              className="h-full w-full object-cover"
            />
            {!active && (
              <div className="absolute inset-0 flex flex-col items-center justify-center gap-2 text-center">
                <Camera size={36} style={{ color: "var(--text-muted)" }} aria-hidden="true" />
                <p className="text-sm font-medium" style={{ color: "var(--text-secondary)" }}>
                  Camera preview is off
                </p>
                <p className="max-w-xs text-xs" style={{ color: "var(--text-muted)" }}>
                  Frames are analyzed locally on your backend server and never sent to third-party APIs.
                </p>
              </div>
            )}
            {active && latest && (
              <div
                className="absolute top-3 left-3 flex items-center gap-2 rounded-lg px-3 py-1.5 backdrop-blur-md"
                style={{ background: "rgba(7, 11, 20, 0.78)" }}
              >
                <VerdictBadge verdict={latest.verdict} />
                <span className="font-mono text-xs font-semibold text-white">
                  {(latest.fake_probability * 100).toFixed(1)}% fake
                </span>
              </div>
            )}
          </div>
          <canvas ref={canvasRef} className="hidden" aria-hidden="true" />
        </div>

        <div className="surface-card flex flex-col gap-4 p-5">
          <div>
            <h2 className="text-base font-semibold">Live Telemetry</h2>
            <p className="text-xs" style={{ color: "var(--text-muted)" }}>
              Rolling synthetic probability over the last 30 frame samples.
            </p>
          </div>

          <div className="grid grid-cols-3 gap-2.5">
            <div className="surface-subtle p-3">
              <p className="text-[11px]" style={{ color: "var(--text-muted)" }}>Fake Prob</p>
              <p className="mt-0.5 font-mono text-lg font-bold">
                {latest ? `${(latest.fake_probability * 100).toFixed(1)}%` : "—"}
              </p>
            </div>
            <div className="surface-subtle p-3">
              <p className="text-[11px]" style={{ color: "var(--text-muted)" }}>Faces</p>
              <p className="mt-0.5 font-mono text-lg font-bold">
                {latest ? latest.faces.length : "—"}
              </p>
            </div>
            <div className="surface-subtle p-3">
              <p className="text-[11px]" style={{ color: "var(--text-muted)" }}>Latency</p>
              <p className="mt-0.5 font-mono text-lg font-bold">
                {latest ? `${latest.processing_ms}ms` : "—"}
              </p>
            </div>
          </div>

          <div className="min-h-[220px] flex-1">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={points} margin={{ top: 8, right: 10, left: -16, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="var(--border-subtle)" />
                <XAxis dataKey="tick" tick={{ fill: "var(--text-muted)", fontSize: 10 }} />
                <YAxis domain={[0, 100]} unit="%" tick={{ fill: "var(--text-muted)", fontSize: 10 }} />
                <Tooltip
                  contentStyle={{
                    background: "var(--bg-surface)",
                    border: "1px solid var(--border-subtle)",
                    borderRadius: "0.5rem",
                    fontSize: "12px",
                  }}
                />
                <ReferenceLine y={55} stroke="#ef4444" strokeDasharray="4 4" />
                <Area
                  type="monotone"
                  dataKey="fakePct"
                  stroke="#38bdf8"
                  fill="rgba(56, 189, 248, 0.2)"
                  strokeWidth={2}
                  isAnimationActive={false}
                />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>
    </div>
  );
}
