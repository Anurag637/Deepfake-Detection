import { useState } from "react";
import { Eye, Layers, ScanFace } from "lucide-react";
import type { AnalysisResponse } from "../types/api";

const LAYER_LABELS: Record<string, { label: string; desc: string }> = {
  heatmap: {
    label: "Saliency Heatmap",
    desc: "Model input-sensitivity overlay highlighting regions driving the synthetic prediction.",
  },
  annotated: {
    label: "Face Boxes",
    desc: "Detected face regions scored individually to isolate localized face-swap edits.",
  },
  ela: {
    label: "ELA (Compression)",
    desc: "Error Level Analysis residual after JPEG re-compression (quality 90). Bright clusters flag edited zones.",
  },
  fft: {
    label: "2D FFT Spectrum",
    desc: "Log magnitude Fourier transform exposing periodic upsampling or GAN checkerboard peaks.",
  },
  noise: {
    label: "Noise Residual",
    desc: "High-pass sensor noise residual map revealing splicing mismatches or unnatural smoothness.",
  },
};

export function MediaCompare({ analysis }: { analysis: AnalysisResponse }) {
  const originalUrl = analysis.artifacts.original;
  const availableOverlays = Object.keys(LAYER_LABELS).filter((k) => Boolean(analysis.artifacts[k]));
  const [selectedLayer, setSelectedLayer] = useState<string>(availableOverlays[0] || "heatmap");
  const [splitPct, setSplitPct] = useState(50);

  if (!originalUrl) return null;

  const activeUrl = analysis.artifacts[selectedLayer];
  const activeMeta = LAYER_LABELS[selectedLayer];

  return (
    <div className="surface-card p-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="flex items-center gap-2 text-base font-semibold">
            <Layers size={17} style={{ color: "var(--accent)" }} aria-hidden="true" />
            Interactive Visual Forensics Inspector
          </h2>
          <p className="mt-0.5 text-xs" style={{ color: "var(--text-muted)" }}>
            Drag the slider to compare the original frame against forensic maps.
            {analysis.saliency_method && selectedLayer === "heatmap"
              ? ` Method: ${analysis.saliency_method}.`
              : ""}
          </p>
        </div>

        {availableOverlays.length > 0 && (
          <div className="flex flex-wrap gap-1.5" role="group" aria-label="Forensic overlay layers">
            {availableOverlays.map((key) => {
              const active = key === selectedLayer;
              return (
                <button
                  key={key}
                  type="button"
                  onClick={() => setSelectedLayer(key)}
                  aria-pressed={active}
                  className={active ? "btn-primary text-xs py-1.5 px-2.5" : "btn-ghost text-xs py-1.5 px-2.5"}
                >
                  <Eye size={13} aria-hidden="true" />
                  {LAYER_LABELS[key].label}
                </button>
              );
            })}
          </div>
        )}
      </div>

      {/* Before / After Comparison Curtain */}
      <div className="mt-4">
        <div
          className="relative mx-auto overflow-hidden rounded-xl border select-none"
          style={{
            borderColor: "var(--border-subtle)",
            background: "#060912",
            maxInlineSize: "52rem",
          }}
        >
          <img
            src={originalUrl}
            alt="Original analyzed media"
            className="block max-h-[460px] w-full object-contain"
          />

          {activeUrl && (
            <div
              className="pointer-events-none absolute inset-0 overflow-hidden"
              style={{ clipPath: `inset(0 ${100 - splitPct}% 0 0)` }}
            >
              <img
                src={activeUrl}
                alt={activeMeta?.label || selectedLayer}
                className="block h-full max-h-[460px] w-full object-contain"
              />
            </div>
          )}

          {activeUrl && (
            <>
              <div
                className="pointer-events-none absolute inset-y-0 w-0.5"
                style={{ left: `${splitPct}%`, background: "var(--accent)" }}
                aria-hidden="true"
              >
                <span
                  className="absolute top-1/2 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 px-1.5 py-0.5 font-mono text-[10px] font-bold shadow-lg"
                  style={{
                    background: "var(--bg-surface)",
                    borderColor: "var(--accent)",
                    color: "var(--text-primary)",
                  }}
                >
                  ⇄
                </span>
              </div>
              <span
                className="pointer-events-none absolute top-2.5 left-2.5 rounded-md px-2 py-0.5 text-[11px] font-semibold"
                style={{ background: "rgba(7, 11, 20, 0.78)", color: "#f8fafc" }}
              >
                {activeMeta?.label || selectedLayer}
              </span>
              <span
                className="pointer-events-none absolute top-2.5 right-2.5 rounded-md px-2 py-0.5 text-[11px] font-semibold"
                style={{ background: "rgba(7, 11, 20, 0.78)", color: "#f8fafc" }}
              >
                Original
              </span>
            </>
          )}
        </div>

        {activeUrl && (
          <div className="mx-auto mt-3 flex max-w-[52rem] flex-col gap-1.5 sm:flex-row sm:items-center sm:justify-between">
            <label htmlFor="split-slider" className="text-xs font-medium" style={{ color: "var(--text-secondary)" }}>
              Compare position: <span className="font-mono">{splitPct}%</span>
            </label>
            <input
              id="split-slider"
              type="range"
              min={0}
              max={100}
              value={splitPct}
              onChange={(e) => setSplitPct(Number(e.target.value))}
              className="w-full sm:max-w-xs"
            />
          </div>
        )}
        {activeMeta && (
          <p className="mt-2 text-center text-xs" style={{ color: "var(--text-muted)" }}>
            {activeMeta.desc}
          </p>
        )}
      </div>

      {/* Face Crop Forensics Strip */}
      {analysis.faces.length > 0 && (
        <div className="mt-6 border-t pt-4" style={{ borderColor: "var(--border-subtle)" }}>
          <h3 className="flex items-center gap-1.5 text-sm font-semibold">
            <ScanFace size={16} style={{ color: "var(--accent)" }} aria-hidden="true" />
            Isolated Face Crop Analysis ({analysis.faces.length})
          </h3>
          <div className="mt-3 grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6">
            {analysis.faces.map((fc) => {
              const prob = fc.fake_probability ?? 0;
              const toneColor =
                prob >= 0.55
                  ? "var(--tone-danger)"
                  : prob >= 0.35
                    ? "var(--tone-warn)"
                    : "var(--tone-safe)";
              return (
                <figure
                  key={fc.index}
                  className="surface-subtle overflow-hidden"
                >
                  {fc.crop_artifact && (
                    <img
                      src={fc.crop_artifact}
                      alt={`Detected face ${fc.index + 1}`}
                      className="aspect-square w-full object-cover"
                    />
                  )}
                  <figcaption className="p-2 text-center text-[11px]">
                    <p className="font-semibold">Face #{fc.index + 1}</p>
                    <p className="font-mono font-semibold" style={{ color: toneColor }}>
                      {(prob * 100).toFixed(1)}% fake
                    </p>
                    <p style={{ color: "var(--text-muted)" }}>{fc.detector}</p>
                  </figcaption>
                </figure>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
}
