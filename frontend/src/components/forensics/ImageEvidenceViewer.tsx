import { type PointerEvent, useRef, useState } from "react";
import { RotateCcw, ZoomIn, ZoomOut } from "lucide-react";
import type { AnalysisResponse } from "../../types/api";
import { Button } from "../ui";
import { BeforeAfterSlider } from "./BeforeAfterSlider";

type LayerId = "original" | "annotated" | "heatmap" | "ela" | "fft" | "noise";

const LAYER_INFO: Record<LayerId, { label: string; caption: string; limit: string }> = {
  original: {
    label: "Original",
    caption: "Resized copy of the analyzed image used as the baseline reference.",
    limit: "Re-encoding or screenshots erase subtle source pixels before upload.",
  },
  annotated: {
    label: "Faces",
    caption: "Detected face regions scored individually to surface localized face swaps.",
    limit: "Missed or heavily angled faces are not scored separately.",
  },
  heatmap: {
    label: "Heatmap",
    caption: "Gradient-times-input saliency map showing which pixels influenced the model most.",
    limit: "High sensitivity marks where the model looked, not guaranteed tampering.",
  },
  ela: {
    label: "ELA",
    caption: "Error Level Analysis highlighting differences after JPEG re-compression at quality 90.",
    limit: "Repeated social-media saves flatten ELA contrast and can trigger false bright spots.",
  },
  fft: {
    label: "FFT",
    caption: "2D Fourier magnitude spectrum exposing periodic upsampling or grid-like patterns.",
    limit: "Regular real-world textures (fabrics, buildings, moire) also create bright peaks.",
  },
  noise: {
    label: "Noise",
    caption: "High-pass residual map revealing sensor-noise uniformity across regions.",
    limit: "Heavy smoothing, denoising, or portrait-mode blur mimics synthetic smoothness.",
  },
};

const ORDER: LayerId[] = ["original", "annotated", "heatmap", "ela", "fft", "noise"];

export function ImageEvidenceViewer({ analysis }: { analysis: AnalysisResponse }) {
  const available = ORDER.filter((k) => Boolean(analysis.artifacts[k]));
  const [layer, setLayer] = useState<LayerId>(available[0] ?? "original");
  const [compareMode, setCompareMode] = useState(false);
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const dragRef = useRef<{ x: number; y: number; startX: number; startY: number } | null>(null);

  const originalUrl = analysis.artifacts.original;
  const activeUrl = analysis.artifacts[layer];
  const meta = LAYER_INFO[layer];
  const canCompare = layer !== "original" && Boolean(originalUrl) && Boolean(activeUrl);

  const resetView = () => {
    setZoom(1);
    setPan({ x: 0, y: 0 });
  };

  const onPointerDown = (e: PointerEvent<HTMLDivElement>) => {
    if (zoom <= 1 || compareMode) return;
    dragRef.current = { x: e.clientX, y: e.clientY, startX: pan.x, startY: pan.y };
    e.currentTarget.setPointerCapture(e.pointerId);
  };

  const onPointerMove = (e: PointerEvent<HTMLDivElement>) => {
    if (!dragRef.current) return;
    setPan({
      x: dragRef.current.startX + (e.clientX - dragRef.current.x),
      y: dragRef.current.startY + (e.clientY - dragRef.current.y),
    });
  };

  const onPointerUp = () => {
    dragRef.current = null;
  };

  if (available.length === 0) return null;

  return (
    <section className="vl-stage p-4 space-y-4" aria-label="Image evidence viewer">
      {/* Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap gap-1" role="group" aria-label="Forensic view layers">
          {available.map((id) => {
            const active = id === layer;
            return (
              <button
                key={id}
                type="button"
                aria-pressed={active}
                onClick={() => {
                  setLayer(id);
                  if (id === "original") setCompareMode(false);
                }}
                className="rounded-[6px] border px-3 py-1.5 text-[13px] font-medium cursor-pointer"
                style={{
                  background: active ? "var(--stage-text)" : "transparent",
                  color: active ? "var(--stage)" : "var(--stage-text)",
                  borderColor: active ? "var(--stage-text)" : "var(--stage-border)",
                }}
              >
                {LAYER_INFO[id].label}
              </button>
            );
          })}
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          {canCompare && (
            <button
              type="button"
              aria-pressed={compareMode}
              onClick={() => {
                setCompareMode((v) => !v);
                resetView();
              }}
              className="rounded-[6px] border px-2.5 py-1.5 text-[13px] font-medium cursor-pointer"
              style={{
                background: compareMode ? "var(--accent)" : "transparent",
                color: compareMode ? "var(--accent-contrast)" : "var(--stage-text)",
                borderColor: compareMode ? "var(--accent)" : "var(--stage-border)",
              }}
            >
              Slider
            </button>
          )}
          {!compareMode && (
            <>
              <Button
                variant="quiet"
                size="sm"
                iconOnly
                aria-label="Zoom out"
                disabled={zoom <= 1}
                onClick={() => {
                  const next = Math.max(1, Number((zoom - 0.5).toFixed(1)));
                  setZoom(next);
                  if (next === 1) setPan({ x: 0, y: 0 });
                }}
                style={{ color: "var(--stage-text)", borderColor: "var(--stage-border)" }}
              >
                <ZoomOut size={15} aria-hidden="true" />
              </Button>
              <span className="vl-tabular px-1 text-[12px]" style={{ color: "var(--stage-muted)" }}>
                {Math.round(zoom * 100)}%
              </span>
              <Button
                variant="quiet"
                size="sm"
                iconOnly
                aria-label="Zoom in"
                disabled={zoom >= 4}
                onClick={() => setZoom((z) => Math.min(4, Number((z + 0.5).toFixed(1))))}
                style={{ color: "var(--stage-text)", borderColor: "var(--stage-border)" }}
              >
                <ZoomIn size={15} aria-hidden="true" />
              </Button>
              {zoom > 1 && (
                <Button
                  variant="quiet"
                  size="sm"
                  iconOnly
                  aria-label="Reset zoom"
                  onClick={resetView}
                  style={{ color: "var(--stage-text)", borderColor: "var(--stage-border)" }}
                >
                  <RotateCcw size={14} aria-hidden="true" />
                </Button>
              )}
            </>
          )}
        </div>
      </div>

      {/* Stage Canvas */}
      {compareMode && originalUrl && activeUrl ? (
        <BeforeAfterSlider
          beforeSrc={originalUrl}
          beforeAlt="Original image"
          beforeLabel="Original"
          afterSrc={activeUrl}
          afterAlt={meta.label}
          afterLabel={meta.label}
        />
      ) : (
        <div
          className="flex min-h-[320px] max-h-[540px] items-center justify-center overflow-hidden rounded-[6px] border"
          style={{
            borderColor: "var(--stage-border)",
            cursor: zoom > 1 ? "grab" : "default",
            touchAction: zoom > 1 ? "none" : "auto",
          }}
          onPointerDown={onPointerDown}
          onPointerMove={onPointerMove}
          onPointerUp={onPointerUp}
          onPointerCancel={onPointerUp}
        >
          {activeUrl && (
            <img
              src={activeUrl}
              alt={`${meta.label} forensic view`}
              draggable={false}
              className="block max-h-[540px] w-full object-contain"
              style={{
                transform: `translate(${pan.x}px, ${pan.y}px) scale(${zoom})`,
                transformOrigin: "center center",
              }}
            />
          )}
        </div>
      )}

      {/* One-sentence caption + limit */}
      <p className="text-[13px] leading-relaxed" style={{ color: "var(--stage-muted)" }}>
        <strong style={{ color: "var(--stage-text)" }}>{meta.label}:</strong> {meta.caption}{" "}
        Limit: {meta.limit}
      </p>

      {/* Isolated face strip */}
      {analysis.faces.length > 0 && (
        <div
          className="space-y-3 pt-3"
          style={{ borderBlockStart: "1px solid var(--stage-border)" }}
        >
          <p className="text-[13px] font-medium" style={{ color: "var(--stage-text)" }}>
            Detected face crops ({analysis.faces.length})
          </p>
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 md:grid-cols-6">
            {analysis.faces.map((fc) => {
              const prob = (fc.fake_probability ?? 0) * 100;
              return (
                <figure key={fc.index} className="m-0 space-y-1.5">
                  {fc.crop_artifact && (
                    <img
                      src={fc.crop_artifact}
                      alt={`Detected face ${fc.index + 1}`}
                      className="aspect-square w-full rounded-[6px] border object-cover"
                      style={{ borderColor: "var(--stage-border)" }}
                    />
                  )}
                  <figcaption className="text-[12px] leading-snug">
                    <span className="block" style={{ color: "var(--stage-text)" }}>
                      Face {fc.index + 1}
                    </span>
                    <span
                      className="vl-tabular block"
                      style={{
                        color:
                          prob >= 55
                            ? "var(--fake)"
                            : prob >= 35
                              ? "var(--uncertain)"
                              : "var(--real)",
                      }}
                    >
                      {prob.toFixed(1)}% risk
                    </span>
                  </figcaption>
                </figure>
              );
            })}
          </div>
        </div>
      )}
    </section>
  );
}
