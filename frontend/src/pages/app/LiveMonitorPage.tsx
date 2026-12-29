import { useEffect, useRef, useState } from "react";
import { Camera, CameraOff, Pause, Play, Save } from "lucide-react";
import { IS_HF_SPACE_MODE, api } from "../../lib/api";
import { ESTIMATE_DISCLAIMER } from "../../lib/constants";
import { verdictMeta } from "../../lib/format";
import type { AnalysisResponse } from "../../types/api";
import { Badge, Button, ErrorState, Select, useToast } from "../../components/ui";

interface Reading {
  id: string;
  time: string;
  verdict: string;
  riskPct: number;
  ms: number;
}

export function LiveMonitorPage({ onSaved }: { onSaved?: () => void }) {
  const { toast } = useToast();
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const timerRef = useRef<number | null>(null);
  const busyRef = useRef(false);

  const [active, setActive] = useState(false);
  const [paused, setPaused] = useState(false);
  const [intervalSec, setIntervalSec] = useState("2");
  const [latest, setLatest] = useState<AnalysisResponse | null>(null);
  const [readings, setReadings] = useState<Reading[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);

  const stopCamera = () => {
    if (timerRef.current !== null) {
      window.clearInterval(timerRef.current);
      timerRef.current = null;
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    if (videoRef.current) videoRef.current.srcObject = null;
    setActive(false);
    setPaused(false);
  };

  const startCamera = async () => {
    setError(null);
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
          ? `Camera access denied or unavailable: ${err.message}`
          : "Camera permission was denied."
      );
    }
  };

  const sampleFrame = async (persist = false) => {
    const video = videoRef.current;
    const canvas = canvasRef.current;
    if (!video || !canvas || video.videoWidth === 0 || busyRef.current) return;
    busyRef.current = true;
    try {
      canvas.width = Math.min(720, video.videoWidth);
      canvas.height = Math.round((video.videoHeight / video.videoWidth) * canvas.width);
      const ctx = canvas.getContext("2d");
      if (!ctx) return;
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
      const blob = await new Promise<Blob | null>((resolve) =>
        canvas.toBlob(resolve, "image/jpeg", 0.84)
      );
      if (!blob) return;
      const res = await api.analyzeFrame(blob, persist);
      setLatest(res);
      setReadings((prev) => [
        {
          id: `${Date.now()}-${Math.random()}`,
          time: new Date().toLocaleTimeString([], {
            hour: "2-digit",
            minute: "2-digit",
            second: "2-digit",
          }),
          verdict: res.verdict,
          riskPct: res.fake_probability * 100,
          ms: res.processing_ms,
        },
        ...prev.slice(0, 11),
      ]);
      if (persist) {
        onSaved?.();
        toast("Snapshot saved to History.", "real");
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Frame analysis failed.");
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
    void sampleFrame(false);
    timerRef.current = window.setInterval(() => void sampleFrame(false), Number(intervalSec) * 1000);
    return () => {
      if (timerRef.current !== null) {
        window.clearInterval(timerRef.current);
        timerRef.current = null;
      }
    };
  }, [active, paused, intervalSec]);

  useEffect(() => () => stopCamera(), []);

  const vm = latest ? verdictMeta(latest.verdict) : null;

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <p className="text-[14px] vl-muted max-w-2xl">
          Camera access is requested only after you click Start.{" "}
          {IS_HF_SPACE_MODE
            ? "Each frame is sent to the public ZeroGPU Space and auto-deleted from temporary storage after 30 minutes."
            : "Frames sent to POST /api/analyze/frame are still saved on the backend disk under data/artifacts/ even when not saved to History (backend pipeline writes resized JPEG and face crops unconditionally)."}
        </p>

        <div className="flex flex-wrap items-center gap-2">
          <div className="w-[120px]">
            <Select
              aria-label="Sampling interval"
              value={intervalSec}
              onChange={(e) => setIntervalSec(e.target.value)}
              options={[
                { value: "1", label: "Every 1s" },
                { value: "2", label: "Every 2s" },
                { value: "3", label: "Every 3s" },
                { value: "5", label: "Every 5s" },
              ]}
            />
          </div>

          {!active ? (
            <Button variant="primary" onClick={() => void startCamera()}>
              <Camera size={15} aria-hidden="true" />
              Start
            </Button>
          ) : (
            <>
              <Button variant="secondary" onClick={() => setPaused((p) => !p)}>
                {paused ? <Play size={15} aria-hidden="true" /> : <Pause size={15} aria-hidden="true" />}
                {paused ? "Resume" : "Pause"}
              </Button>
              <Button
                variant="secondary"
                loading={saving}
                onClick={async () => {
                  setSaving(true);
                  await sampleFrame(true);
                  setSaving(false);
                }}
              >
                <Save size={15} aria-hidden="true" />
                Save snapshot
              </Button>
              <Button variant="danger" onClick={stopCamera}>
                <CameraOff size={15} aria-hidden="true" />
                Stop
              </Button>
            </>
          )}
        </div>
      </div>

      {error && <ErrorState title="Live monitor error" message={error} />}

      <div className="grid gap-6 lg:grid-cols-[minmax(0,1.4fr)_minmax(0,1fr)] items-start">
        <div className="vl-stage overflow-hidden p-3">
          <div className="relative aspect-video overflow-hidden rounded-[6px]" style={{ background: "#000" }}>
            <video ref={videoRef} muted playsInline className="h-full w-full object-cover" />
            {!active && (
              <div className="absolute inset-0 flex flex-col items-center justify-center gap-2 text-center px-4">
                <Camera size={28} style={{ color: "var(--stage-muted)" }} aria-hidden="true" />
                <p className="text-[14px]" style={{ color: "var(--stage-text)" }}>
                  Camera is off
                </p>
                <p className="text-[13px]" style={{ color: "var(--stage-muted)" }}>
                  Click Start to allow camera access in this browser.
                </p>
              </div>
            )}
          </div>
          <canvas ref={canvasRef} className="hidden" aria-hidden="true" />
        </div>

        <aside className="vl-panel p-5 space-y-5">
          <div className="space-y-2">
            <h2 className="text-[15px] font-semibold">Current reading</h2>
            {latest && vm ? (
              <div className="space-y-1.5">
                <Badge tone={vm.tone}>{vm.label}</Badge>
                <p className="vl-tabular text-[28px] font-semibold" style={{ color: vm.colorVar }}>
                  {(latest.fake_probability * 100).toFixed(1)}%
                </p>
                <p className="text-[13px] vl-muted">{ESTIMATE_DISCLAIMER}</p>
              </div>
            ) : (
              <p className="text-[14px] vl-muted">No frames scored yet.</p>
            )}
          </div>

          <hr className="vl-divider" />

          <div className="space-y-2">
            <h3 className="text-[14px] font-semibold">Recent readings</h3>
            {readings.length === 0 ? (
              <p className="text-[13px] vl-muted">Readings appear here while monitoring is running.</p>
            ) : (
              <ul className="m-0 list-none divide-y p-0 text-[13px]" style={{ borderColor: "var(--border)" }}>
                {readings.map((r) => {
                  const meta = verdictMeta(r.verdict);
                  return (
                    <li key={r.id} className="flex items-center justify-between gap-2 py-2">
                      <span className="vl-tabular vl-muted">{r.time}</span>
                      <span style={{ color: meta.colorVar }} className="font-medium">
                        {meta.label}
                      </span>
                      <span className="vl-tabular">{r.riskPct.toFixed(1)}%</span>
                    </li>
                  );
                })}
              </ul>
            )}
          </div>
        </aside>
      </div>
    </div>
  );
}
