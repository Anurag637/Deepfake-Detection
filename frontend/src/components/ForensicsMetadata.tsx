import { useState } from "react";
import { Check, Copy, FileText, Info, ShieldAlert, ShieldCheck, TriangleAlert } from "lucide-react";
import type { AnalysisResponse } from "../types/api";
import { formatBytes } from "../lib/format";

export function ForensicsMetadata({ analysis }: { analysis: AnalysisResponse }) {
  const [copied, setCopied] = useState(false);
  const indicators = analysis.image_forensics?.indicators ?? [];
  const meta = analysis.metadata;

  const copyHash = async () => {
    try {
      await navigator.clipboard.writeText(analysis.sha256_hash);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      // Clipboard blocked in non-HTTPS contexts
    }
  };

  return (
    <div className="grid gap-5 lg:grid-cols-2">
      {/* Findings + Classical Signals */}
      <div className="surface-card space-y-4 p-5">
        <h2 className="flex items-center gap-2 text-base font-semibold">
          <TriangleAlert size={17} style={{ color: "var(--accent)" }} aria-hidden="true" />
          Key Findings & Signal Forensics
        </h2>

        {analysis.findings.length > 0 && (
          <ul className="space-y-2">
            {analysis.findings.map((f, i) => {
              const Icon =
                f.severity === "high"
                  ? ShieldAlert
                  : f.severity === "medium" || f.severity === "low"
                    ? TriangleAlert
                    : Info;
              const col =
                f.severity === "high"
                  ? "var(--tone-danger)"
                  : f.severity === "medium"
                    ? "var(--tone-warn)"
                    : f.severity === "low"
                      ? "var(--tone-info)"
                      : "var(--tone-safe)";
              return (
                <li key={i} className="surface-subtle flex gap-2.5 p-3">
                  <Icon size={16} className="mt-0.5 shrink-0" style={{ color: col }} aria-hidden="true" />
                  <div className="min-w-0">
                    <p className="text-xs font-semibold">
                      {f.title}{" "}
                      <span className="font-mono text-[10px] font-normal" style={{ color: "var(--text-muted)" }}>
                        [{f.source}]
                      </span>
                    </p>
                    <p className="mt-0.5 text-xs leading-relaxed" style={{ color: "var(--text-secondary)" }}>
                      {f.detail}
                    </p>
                  </div>
                </li>
              );
            })}
          </ul>
        )}

        {indicators.length > 0 && (
          <div className="grid gap-2.5 pt-1 sm:grid-cols-2">
            {indicators.map((ind) => (
              <div key={ind.name} className="surface-subtle p-3">
                <div className="flex items-center justify-between gap-2">
                  <span className="text-xs font-semibold">{ind.name}</span>
                  <span
                    className="font-mono text-xs font-semibold"
                    style={{
                      color:
                        ind.status === "anomalous"
                          ? "var(--tone-danger)"
                          : ind.status === "elevated"
                            ? "var(--tone-warn)"
                            : "var(--text-secondary)",
                    }}
                  >
                    {ind.value}
                    {ind.unit ? ` ${ind.unit}` : ""}
                  </span>
                </div>
                <p className="mt-1 text-[11px] leading-relaxed" style={{ color: "var(--text-muted)" }}>
                  {ind.interpretation}
                </p>
              </div>
            ))}
          </div>
        )}
      </div>

      {/* Metadata & Chain of Custody */}
      <div className="surface-card space-y-4 p-5">
        <h2 className="flex items-center gap-2 text-base font-semibold">
          <FileText size={17} style={{ color: "var(--accent)" }} aria-hidden="true" />
          Metadata & Evidence Integrity
        </h2>

        <div className="surface-subtle p-3">
          <div className="flex items-center justify-between gap-2">
            <span className="text-[11px] font-semibold uppercase tracking-wider" style={{ color: "var(--text-muted)" }}>
              SHA-256 Chain-of-Custody Digest
            </span>
            <button type="button" onClick={copyHash} className="btn-ghost py-1 px-2 text-xs">
              {copied ? <Check size={13} aria-hidden="true" /> : <Copy size={13} aria-hidden="true" />}
              {copied ? "Copied" : "Copy"}
            </button>
          </div>
          <p className="mt-1 break-all font-mono text-xs" style={{ color: "var(--text-secondary)" }}>
            {analysis.sha256_hash}
          </p>
        </div>

        <dl className="grid grid-cols-2 gap-x-4 gap-y-2.5 text-xs">
          {[
            ["Filename", analysis.filename],
            ["Format", meta?.format || analysis.mime_type],
            ["File Size", formatBytes(analysis.file_size_bytes)],
            [
              "Dimensions",
              analysis.width && analysis.height
                ? `${analysis.width} × ${analysis.height} px`
                : analysis.duration_sec
                  ? `${analysis.duration_sec.toFixed(1)} s`
                  : "—",
            ],
            ["Camera", [meta?.camera_make, meta?.camera_model].filter(Boolean).join(" ") || "Not present"],
            ["Software", meta?.software || "Not present"],
            ["Captured", meta?.datetime_original || "Not present"],
            [
              "C2PA Hint",
              meta?.has_c2pa_hint ? "Marker detected" : "Not detected",
            ],
          ].map(([k, v]) => (
            <div key={String(k)} className="min-w-0 border-b pb-2" style={{ borderColor: "var(--border-subtle)" }}>
              <dt style={{ color: "var(--text-muted)" }}>{k}</dt>
              <dd className="mt-0.5 truncate font-medium" title={String(v)}>
                {v}
              </dd>
            </div>
          ))}
        </dl>

        {meta && meta.ai_software_markers.length > 0 && (
          <div className="badge-base badge-danger">
            <ShieldAlert size={13} aria-hidden="true" />
            <span>AI Markers: {meta.ai_software_markers.join(", ")}</span>
          </div>
        )}
        {meta?.has_c2pa_hint && (
          <div className="badge-base badge-safe">
            <ShieldCheck size={13} aria-hidden="true" />
            <span>JUMBF / C2PA Content Credential hint present</span>
          </div>
        )}

        {meta && Object.keys(meta.exif_tags).length > 0 && (
          <details className="surface-subtle p-3">
            <summary className="cursor-pointer text-xs font-semibold">
              Raw EXIF / File Info Tags ({Object.keys(meta.exif_tags).length})
            </summary>
            <div className="mt-2 max-h-48 overflow-auto font-mono text-[11px]">
              {Object.entries(meta.exif_tags).map(([k, v]) => (
                <div
                  key={k}
                  className="flex justify-between gap-3 border-b py-1"
                  style={{ borderColor: "var(--border-subtle)" }}
                >
                  <span className="shrink-0 font-semibold" style={{ color: "var(--text-muted)" }}>
                    {k}
                  </span>
                  <span className="truncate text-end" title={v}>
                    {v}
                  </span>
                </div>
              ))}
            </div>
          </details>
        )}
      </div>
    </div>
  );
}
