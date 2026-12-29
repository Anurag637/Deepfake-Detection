import { useEffect, useState } from "react";
import { Cpu, ExternalLink, Loader2, Play, Square, Terminal } from "lucide-react";
import { api } from "../lib/api";
import type { ModelInfoResponse } from "../types/api";

export function ModelsLabPage() {
  const [models, setModels] = useState<ModelInfoResponse[]>([]);
  const [busyKey, setBusyKey] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const refresh = async () => {
    try {
      setModels(await api.listModels());
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load model registry.");
    }
  };

  useEffect(() => {
    void refresh();
  }, []);

  const loadOne = async (key: string) => {
    setBusyKey(key);
    setError(null);
    try {
      await api.loadModel(key);
      await refresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : `Failed loading ${key}`);
    } finally {
      setBusyKey(null);
    }
  };

  const unloadOne = async (key: string) => {
    setBusyKey(key);
    setError(null);
    try {
      await api.unloadModel(key);
      await refresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : `Failed unloading ${key}`);
    } finally {
      setBusyKey(null);
    }
  };

  const cliCommands = [
    {
      label: "Fine-tune a custom backbone (timm + AMP fp16)",
      cmd: "python src/train.py --dataset ./dataset --model efficientnet_b2 --epochs 12 --batch-size 32",
    },
    {
      label: "Evaluate checkpoint (ROC-AUC, EER, Confusion Matrix)",
      cmd: "python src/evaluate.py --weights ./models/best_efficientnet_b2.pt --dataset ./dataset/val",
    },
    {
      label: "CLI image forensics dossier",
      cmd: "python src/detect.py --input ./sample.jpg --save",
    },
    {
      label: "CLI video + audio deepfake analyzer",
      cmd: "python src/video_detect.py --input ./clip.mp4 --max-frames 24",
    },
    {
      label: "Real-time OpenCV webcam HUD",
      cmd: "python src/webcam_detect.py --model community_forensics_vit",
    },
  ];

  return (
    <div className="space-y-6">
      <header>
        <h1 id="main-heading" tabIndex={-1} className="text-2xl font-bold">
          Model Registry & ML Lab
        </h1>
        <p className="mt-1 text-sm" style={{ color: "var(--text-secondary)" }}>
          Pretrained Hugging Face ensemble powering VeriLens AI. Preload models into GPU VRAM or inspect provenance, licenses, and custom training CLI scripts.
        </p>
      </header>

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
          {error}
        </div>
      )}

      <div className="grid gap-4 lg:grid-cols-2">
        {models.map((m) => (
          <article key={m.key} className="surface-card flex flex-col justify-between gap-4 p-5">
            <div className="space-y-2.5">
              <div className="flex flex-wrap items-start justify-between gap-2">
                <div>
                  <div className="flex flex-wrap items-center gap-2">
                    <h2 className="text-base font-semibold">{m.display_name}</h2>
                    <span className="badge-base badge-info">{m.modality.toUpperCase()}</span>
                  </div>
                  <p className="mt-0.5 font-mono text-[11px]" style={{ color: "var(--text-muted)" }}>
                    {m.hf_id}
                  </p>
                </div>
                <span className={`badge-base ${m.loaded ? "badge-safe" : m.cached_locally ? "badge-warn" : "badge-info"}`}>
                  <Cpu size={12} aria-hidden="true" />
                  {m.loaded ? `Loaded (${m.device})` : m.cached_locally ? "Cached" : "Remote HF"}
                </span>
              </div>

              <p className="text-xs leading-relaxed" style={{ color: "var(--text-secondary)" }}>
                {m.description}
              </p>

              <dl className="grid grid-cols-2 gap-2 text-[11px] sm:grid-cols-4">
                {[
                  ["Arch", m.short_name],
                  ["Weights", `${m.size_mb.toFixed(1)} MB`],
                  ["Weight", m.enabled ? m.weight.toFixed(2) : "OFF"],
                  ["License", m.license],
                ].map(([k, v]) => (
                  <div key={k} className="surface-subtle px-2.5 py-1.5">
                    <dt style={{ color: "var(--text-muted)" }}>{k}</dt>
                    <dd className="font-mono font-semibold">{v}</dd>
                  </div>
                ))}
              </dl>

              {m.caveat && (
                <p className="text-[11px]" style={{ color: "var(--tone-warn)" }}>
                  Note: {m.caveat}
                </p>
              )}
              {m.load_time_ms !== null && (
                <p className="font-mono text-[11px]" style={{ color: "var(--text-muted)" }}>
                  Last load time: {m.load_time_ms} ms
                </p>
              )}
            </div>

            <div className="flex flex-wrap items-center justify-between gap-2 border-t pt-3" style={{ borderColor: "var(--border-subtle)" }}>
              <a
                href={m.source_url}
                target="_blank"
                rel="noreferrer"
                className="inline-flex items-center gap-1 text-xs font-medium"
                style={{ color: "var(--accent)" }}
              >
                Model Card <ExternalLink size={12} aria-hidden="true" />
              </a>

              <div className="flex gap-2">
                {m.loaded ? (
                  <button
                    type="button"
                    className="btn-ghost text-xs"
                    disabled={busyKey === m.key}
                    onClick={() => unloadOne(m.key)}
                  >
                    <Square size={13} aria-hidden="true" />
                    Unload
                  </button>
                ) : (
                  <button
                    type="button"
                    className="btn-primary text-xs"
                    disabled={busyKey === m.key}
                    onClick={() => loadOne(m.key)}
                  >
                    {busyKey === m.key ? (
                      <Loader2 size={13} className="animate-spin" aria-hidden="true" />
                    ) : (
                      <Play size={13} aria-hidden="true" />
                    )}
                    {busyKey === m.key ? "Loading…" : "Preload"}
                  </button>
                )}
              </div>
            </div>
          </article>
        ))}
      </div>

      {/* Custom Training & Evaluation CLI */}
      <section className="surface-card space-y-3 p-5">
        <h2 className="flex items-center gap-2 text-base font-semibold">
          <Terminal size={17} style={{ color: "var(--accent)" }} aria-hidden="true" />
          Custom Training, Evaluation & CLI Suite
        </h2>
        <p className="text-xs" style={{ color: "var(--text-secondary)" }}>
          Train and benchmark your own deepfake detector checkpoints on FaceForensics++, DFDC, or custom datasets using the included PyTorch + timm pipeline in <code className="font-mono">src/</code>.
        </p>
        <div className="space-y-2.5">
          {cliCommands.map((c) => (
            <div key={c.label} className="surface-subtle p-3">
              <p className="text-xs font-semibold">{c.label}</p>
              <pre
                className="mt-1.5 overflow-x-auto rounded-md p-2.5 font-mono text-[11px]"
                style={{ background: "#060b14", color: "#e2e8f0" }}
              >
                {c.cmd}
              </pre>
            </div>
          ))}
        </div>
      </section>
    </div>
  );
}
