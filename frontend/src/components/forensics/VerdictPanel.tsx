import { AlertTriangle, Download, FileJson } from "lucide-react";
import type { AnalysisResponse } from "../../types/api";
import { IS_HF_SPACE_MODE, api, resolveHfPdfUrl } from "../../lib/api";
import { ESTIMATE_DISCLAIMER } from "../../lib/constants";
import { verdictMeta } from "../../lib/format";
import { Badge, Button, ScoreBar } from "../ui";

export interface VerdictPanelProps {
  analysis: AnalysisResponse;
  isSample?: boolean;
  compact?: boolean;
}

export function VerdictPanel({ analysis, isSample = false, compact = false }: VerdictPanelProps) {
  const vm = verdictMeta(analysis.verdict);
  const riskPct = Math.round(analysis.fake_probability * 1000) / 10;

  const allModels = [...analysis.model_scores, ...analysis.audio_model_scores];
  const validModels = allModels.filter((m) => !m.error);
  const failedModels = allModels.filter((m) => Boolean(m.error));
  const primaryIsFake = analysis.fake_probability >= 0.5;
  const agreeingCount = validModels.filter(
    (m) => (m.fake_probability >= 0.5) === primaryIsFake
  ).length;

  const warnings = analysis.findings.filter(
    (f) => f.severity === "high" || f.severity === "medium"
  );

  return (
    <aside className="vl-panel p-5 space-y-5" aria-label="Analysis verdict">
      <div className="space-y-2">
        <div className="flex items-center justify-between gap-2">
          <Badge tone={vm.tone}>{vm.label}</Badge>
          {isSample && <Badge tone="neutral">Sample</Badge>}
        </div>

        <div className="flex items-baseline gap-2 pt-1">
          <span
            className="vl-tabular text-[32px] font-semibold leading-none"
            style={{ color: vm.colorVar }}
          >
            {riskPct.toFixed(1)}%
          </span>
          <span className="text-[14px] vl-muted">risk score</span>
        </div>

        <p className="text-[13px] vl-muted leading-snug">{ESTIMATE_DISCLAIMER}</p>
      </div>

      <hr className="vl-divider" />

      <div className="flex items-center justify-between text-[14px]">
        <span className="vl-muted">Model agreement</span>
        <span className="vl-tabular font-medium">
          {validModels.length > 0
            ? `${agreeingCount} of ${validModels.length} agree`
            : "No models returned a score"}
        </span>
      </div>

      {allModels.length > 0 && (
        <div className="space-y-3">
          <h2 className="text-[14px] font-semibold">Model scores</h2>
          <div className="space-y-3">
            {validModels.map((m) => {
              const pct = m.fake_probability * 100;
              const tone =
                pct >= 55 ? "fake" : pct >= 35 ? "uncertain" : "real";
              return (
                <ScoreBar
                  key={`${m.modality}-${m.model_key}`}
                  label={m.short_name}
                  sublabel={m.modality === "audio" ? "Audio" : "Vision"}
                  value={pct}
                  tone={tone}
                  valueText={`${pct.toFixed(1)}%`}
                />
              );
            })}
          </div>
        </div>
      )}

      {failedModels.length > 0 && (
        <div className="space-y-1.5">
          <h2 className="text-[14px] font-semibold">Failed models</h2>
          <ul className="m-0 list-none space-y-1 p-0 text-[13px]">
            {failedModels.map((m) => (
              <li key={`${m.modality}-${m.model_key}`} style={{ color: "var(--fake)" }}>
                {m.display_name}: {m.error}
              </li>
            ))}
          </ul>
        </div>
      )}

      {!compact && warnings.length > 0 && (
        <div className="space-y-2">
          <h2 className="flex items-center gap-1.5 text-[14px] font-semibold">
            <AlertTriangle size={14} style={{ color: "var(--uncertain)" }} aria-hidden="true" />
            Warnings
          </h2>
          <ul className="m-0 list-none space-y-2 p-0 text-[13px] vl-muted">
            {warnings.slice(0, 4).map((w, idx) => (
              <li key={idx}>
                <span className="font-medium" style={{ color: "var(--text)" }}>
                  {w.title}.
                </span>{" "}
                {w.detail}
              </li>
            ))}
          </ul>
        </div>
      )}

      {!isSample && (
        <>
          <hr className="vl-divider" />
          <div className="flex flex-col gap-2">
            {IS_HF_SPACE_MODE ? (
              <>
                <Button
                  variant="primary"
                  className="w-full"
                  onClick={async () => {
                    const url = await resolveHfPdfUrl(analysis.id);
                    if (url) window.open(url, "_blank", "noreferrer");
                  }}
                >
                  <Download size={15} aria-hidden="true" />
                  Download PDF report
                </Button>
                <Button
                  variant="secondary"
                  className="w-full"
                  onClick={() => {
                    const blob = new Blob([JSON.stringify(analysis, null, 2)], {
                      type: "application/json",
                    });
                    const u = URL.createObjectURL(blob);
                    const a = document.createElement("a");
                    a.href = u;
                    a.download = `verilens_${analysis.id.slice(0, 8)}.json`;
                    a.click();
                    URL.revokeObjectURL(u);
                  }}
                >
                  <FileJson size={15} aria-hidden="true" />
                  Export JSON
                </Button>
              </>
            ) : (
              <>
                <a href={api.pdfUrl(analysis.id)} download className="vl-btn vl-btn-primary w-full">
                  <Download size={15} aria-hidden="true" />
                  Download PDF report
                </a>
                <a href={api.jsonUrl(analysis.id)} download className="vl-btn vl-btn-secondary w-full">
                  <FileJson size={15} aria-hidden="true" />
                  Export JSON
                </a>
              </>
            )}
          </div>
        </>
      )}

      {isSample && (
        <p className="text-[12px] vl-muted">
          Output generated by the local VeriLens AI pipeline on a test portrait ({analysis.processing_ms} ms). Models disagreed, so the verdict is reported as Uncertain rather than forced.
        </p>
      )}
    </aside>
  );
}

/** Small action helper for compact download links */
export function DownloadPdfButton({ id }: { id: string }) {
  return (
    <Button
      variant="secondary"
      size="sm"
      onClick={() => {
        window.location.href = api.pdfUrl(id);
      }}
    >
      <Download size={14} aria-hidden="true" />
      PDF
    </Button>
  );
}
