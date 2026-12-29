import { useState } from "react";
import type { AnalysisResponse } from "../../types/api";
import { METADATA_DISCLAIMER } from "../../lib/constants";
import { formatBytes } from "../../lib/format";
import { Badge, CopyField, Tabs } from "../ui";

export function EvidenceDetailsTabs({ analysis }: { analysis: AnalysisResponse }) {
  const [tab, setTab] = useState("metadata");
  const meta = analysis.metadata;

  return (
    <section className="vl-panel overflow-hidden" aria-label="Evidence details">
      <div className="px-4 pt-2">
        <Tabs
          label="Evidence detail sections"
          value={tab}
          onChange={setTab}
          items={[
            { id: "metadata", label: "Metadata" },
            { id: "c2pa", label: "C2PA" },
            { id: "hash", label: "Hash" },
            { id: "signals", label: `Signals (${analysis.findings.length})` },
          ]}
        />
      </div>

      <div className="p-5">
        {tab === "metadata" && (
          <div className="space-y-4">
            <p
              className="rounded-[6px] border px-3 py-2 text-[13px] vl-muted"
              style={{ borderColor: "var(--border)", background: "var(--bg)" }}
            >
              {METADATA_DISCLAIMER}
            </p>

            <div className="vl-table-wrap">
              <table className="vl-table">
                <caption className="visually-hidden">File and EXIF metadata</caption>
                <thead>
                  <tr>
                    <th scope="col">Field</th>
                    <th scope="col">Value</th>
                  </tr>
                </thead>
                <tbody>
                  {[
                    ["Filename", analysis.filename],
                    ["Format", meta?.format || analysis.mime_type],
                    ["File size", formatBytes(analysis.file_size_bytes)],
                    [
                      "Dimensions",
                      analysis.width && analysis.height
                        ? `${analysis.width} × ${analysis.height} px`
                        : analysis.duration_sec
                          ? `${analysis.duration_sec.toFixed(2)} s`
                          : "—",
                    ],
                    [
                      "Camera",
                      [meta?.camera_make, meta?.camera_model].filter(Boolean).join(" ") ||
                        "Not present",
                    ],
                    ["Software", meta?.software || "Not present"],
                    ["Captured", meta?.datetime_original || "Not present"],
                  ].map(([k, v]) => (
                    <tr key={String(k)}>
                      <th scope="row" className="font-medium vl-muted">
                        {k}
                      </th>
                      <td data-label="Value">{v}</td>
                    </tr>
                  ))}
                  {meta &&
                    Object.entries(meta.exif_tags).map(([k, v]) => (
                      <tr key={`exif-${k}`}>
                        <th scope="row" className="font-medium vl-muted">
                          {k}
                        </th>
                        <td data-label="Value" className="break-all">
                          {v}
                        </td>
                      </tr>
                    ))}
                </tbody>
              </table>
            </div>
          </div>
        )}

        {tab === "c2pa" && (
          <div className="space-y-3 text-[14px]">
            <div className="flex items-center gap-2">
              <Badge tone={meta?.has_c2pa_hint ? "real" : "neutral"}>
                {meta?.has_c2pa_hint ? "JUMBF / C2PA marker found" : "No C2PA marker found"}
              </Badge>
            </div>
            <p className="vl-muted">
              VeriLens scans file bytes for a JUMBF/C2PA header marker only. It does{" "}
              <strong style={{ color: "var(--text)" }}>not</strong> perform cryptographic signature
              verification against a certificate authority. Verify flagged markers using an official
              Content Credentials verifier.
            </p>
            {meta && meta.ai_software_markers.length > 0 && (
              <div className="pt-2">
                <p className="font-medium">AI software markers in file metadata</p>
                <p className="mt-1 vl-muted">{meta.ai_software_markers.join(", ")}</p>
              </div>
            )}
          </div>
        )}

        {tab === "hash" && (
          <div className="space-y-3">
            <CopyField label="SHA-256 digest" value={analysis.sha256_hash} />
            <p className="text-[13px] vl-muted">
              Computed on the uploaded bytes before resizing or conversion so you can verify file
              integrity later.
            </p>
          </div>
        )}

        {tab === "signals" && (
          <div className="space-y-3">
            {analysis.findings.length === 0 ? (
              <p className="text-[14px] vl-muted">No additional signal findings recorded.</p>
            ) : (
              <ul className="m-0 list-none divide-y p-0" style={{ borderColor: "var(--border)" }}>
                {analysis.findings.map((f, i) => (
                  <li key={i} className="py-3 first:pt-0 last:pb-0">
                    <div className="flex flex-wrap items-center gap-2">
                      <Badge
                        tone={
                          f.severity === "high"
                            ? "fake"
                            : f.severity === "medium"
                              ? "uncertain"
                              : "neutral"
                        }
                      >
                        {f.severity === "high"
                          ? "High"
                          : f.severity === "medium"
                            ? "Medium"
                            : f.severity === "low"
                              ? "Low"
                              : "Info"}
                      </Badge>
                      <span className="text-[14px] font-medium">{f.title}</span>
                      <span className="text-[12px] vl-muted">{f.source}</span>
                    </div>
                    <p className="mt-1 text-[14px] vl-muted">{f.detail}</p>
                  </li>
                ))}
              </ul>
            )}
          </div>
        )}
      </div>
    </section>
  );
}
