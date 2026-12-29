import { Download, FileJson, Fingerprint, Gauge } from "lucide-react";
import type { AnalysisResponse } from "../types/api";
import { api } from "../lib/api";
import { verdictTone } from "../lib/format";
import { VerdictBadge } from "./VerdictBadge";

interface VerdictGaugeProps {
  analysis: AnalysisResponse;
}

export function VerdictGauge({ analysis }: VerdictGaugeProps) {
  const tone = verdictTone(analysis.verdict);
  const auth = Math.max(0, Math.min(100, analysis.authenticity_score));
  const fakePct = Math.max(0, Math.min(100, analysis.fake_probability * 100));
  const plainHeadline =
    analysis.verdict === "Likely Manipulated"
      ? "LIKELY FAKE / AI-GENERATED"
      : analysis.verdict === "Authentic"
        ? "LIKELY REAL / AUTHENTIC"
        : analysis.verdict === "Suspicious"
          ? "SUSPICIOUS — LEANING FAKE"
          : "UNCERTAIN — MIXED SIGNALS";
  // Semicircle arc length for r=74 is pi * 74 ≈ 232.48
  const r = 74;
  const circumference = Math.PI * r;
  const dashOffset = circumference * (1 - auth / 100);

  const allModels = [...analysis.model_scores, ...analysis.audio_model_scores];
  const trackChips: Array<{ label: string; score: number }> = [];
  if (analysis.neural_score !== null && analysis.neural_score !== undefined) {
    trackChips.push({ label: "Visual", score: analysis.neural_score });
  }
  if (analysis.face_score !== null && analysis.face_score !== undefined) {
    trackChips.push({ label: "Faces", score: analysis.face_score });
  }
  if (analysis.audio_score !== null && analysis.audio_score !== undefined) {
    trackChips.push({ label: "Audio", score: analysis.audio_score });
  }

  return (
    <div className="surface-card p-5">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <p className="text-xs font-semibold uppercase tracking-wider" style={{ color: "var(--text-muted)" }}>
            Forensic Verdict
          </p>
          <div className="mt-2 flex flex-wrap items-center gap-2.5">
            <VerdictBadge verdict={analysis.verdict} />
            <span className="text-sm font-bold tracking-tight" style={{ color: tone.colorVar }}>
              {plainHeadline}
            </span>
            <span className="font-mono tabular-nums text-xs" style={{ color: "var(--text-muted)" }}>
              · {analysis.processing_ms} ms
            </span>
          </div>
        </div>
        <div className="flex flex-wrap gap-2">
          <a
            href={api.pdfUrl(analysis.id)}
            className="btn-ghost"
            download
          >
            <Download size={14} aria-hidden="true" />
            PDF Report
          </a>
          <a
            href={api.jsonUrl(analysis.id)}
            className="btn-ghost"
            download
          >
            <FileJson size={14} aria-hidden="true" />
            JSON
          </a>
        </div>
      </div>

      <div className="mt-4 grid gap-5 lg:grid-cols-[240px_1fr]">
        {/* Semicircle Authenticity Gauge */}
        <div className="surface-subtle flex flex-col items-center justify-center p-4">
          <svg
            viewBox="0 0 180 108"
            className="w-full max-w-[210px]"
            role="img"
            aria-label={`Authenticity score ${auth.toFixed(0)} out of 100`}
          >
            <path
              d="M 16 92 A 74 74 0 0 1 164 92"
              fill="none"
              stroke="var(--border-subtle)"
              strokeWidth="14"
              strokeLinecap="round"
            />
            <path
              d="M 16 92 A 74 74 0 0 1 164 92"
              fill="none"
              stroke={tone.colorVar}
              strokeWidth="14"
              strokeLinecap="round"
              strokeDasharray={circumference}
              strokeDashoffset={dashOffset}
              style={{ transition: "stroke-dashoffset 0.55s ease" }}
            />
            <text
              x="90"
              y="76"
              textAnchor="middle"
              fill="var(--text-primary)"
              style={{ fontSize: "30px", fontWeight: 700, fontFamily: "var(--font-display)" }}
            >
              {auth.toFixed(0)}
            </text>
            <text
              x="90"
              y="96"
              textAnchor="middle"
              fill="var(--text-muted)"
              style={{ fontSize: "10px", fontWeight: 600, letterSpacing: "0.08em" }}
            >
              AUTHENTICITY / 100
            </text>
          </svg>

          <div className="mt-2 grid w-full grid-cols-3 gap-2 text-center">
            <div>
              <p className="text-[11px]" style={{ color: "var(--text-muted)" }}>
                Fake %
              </p>
              <p className="font-mono text-sm font-semibold">
                {(analysis.fake_probability * 100).toFixed(1)}%
              </p>
            </div>
            <div>
              <p className="text-[11px]" style={{ color: "var(--text-muted)" }}>
                Confidence
              </p>
              <p className="font-mono text-sm font-semibold">
                {(analysis.confidence * 100).toFixed(0)}%
              </p>
            </div>
            <div>
              <p className="text-[11px]" style={{ color: "var(--text-muted)" }}>
                Agreement
              </p>
              <p className="font-mono text-sm font-semibold">
                {(analysis.agreement_score * 100).toFixed(0)}%
              </p>
            </div>
          </div>
        </div>

        {/* Summary + Risk Meter + Model Score Breakdown */}
        <div className="min-w-0 space-y-4">
          {/* Unambiguous 0% Real -> 100% Fake horizontal meter */}
          <div className="surface-subtle space-y-2 p-3.5">
            <div className="flex items-center justify-between text-[11px] font-semibold">
              <span style={{ color: "var(--tone-safe)" }}>0% REAL</span>
              <span className="font-mono tabular-nums" style={{ color: "var(--text-primary)" }}>
                AI / Fake Risk: {fakePct.toFixed(1)}%
              </span>
              <span style={{ color: "var(--tone-danger)" }}>100% FAKE</span>
            </div>
            <div
              className="h-2.5 w-full overflow-hidden rounded-full"
              style={{ background: "var(--border-subtle)" }}
              aria-hidden="true"
            >
              <div
                className="h-full rounded-full transition-all duration-500"
                style={{ width: `${Math.max(2, fakePct)}%`, background: tone.colorVar }}
              />
            </div>
            {trackChips.length > 0 && (
              <div className="flex flex-wrap gap-2 pt-1">
                {trackChips.map((chip) => {
                  const tag =
                    chip.score >= 0.55 ? "Fake" : chip.score >= 0.35 ? "Suspicious" : "Real";
                  const c =
                    chip.score >= 0.55
                      ? "var(--tone-danger)"
                      : chip.score >= 0.35
                        ? "var(--tone-warn)"
                        : "var(--tone-safe)";
                  return (
                    <span
                      key={chip.label}
                      className="rounded-md border px-2 py-0.5 font-mono tabular-nums text-[11px]"
                      style={{
                        borderColor: "var(--border-subtle)",
                        background: "var(--bg-surface)",
                        color: "var(--text-secondary)",
                      }}
                    >
                      {chip.label}: <strong style={{ color: c }}>{tag} ({Math.round(chip.score * 100)}%)</strong>
                    </span>
                  );
                })}
              </div>
            )}
          </div>

          <p className="text-sm leading-relaxed" style={{ color: "var(--text-secondary)" }}>
            {analysis.summary}
          </p>

          {allModels.length > 0 && (
            <div className="space-y-2.5">
              <div className="flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider" style={{ color: "var(--text-muted)" }}>
                <Gauge size={13} aria-hidden="true" />
                <span>Neural Ensemble Breakdown</span>
              </div>
              <div className="space-y-2">
                {allModels.map((ms) => {
                  const pct = Math.round(ms.fake_probability * 100);
                  const barColor =
                    ms.error
                      ? "var(--text-muted)"
                      : ms.fake_probability >= 0.55
                        ? "var(--tone-danger)"
                        : ms.fake_probability >= 0.35
                          ? "var(--tone-warn)"
                          : "var(--tone-safe)";
                  return (
                    <div key={`${ms.modality}-${ms.model_key}`} className="surface-subtle px-3 py-2">
                      <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                        <div className="min-w-0">
                          <span className="font-semibold" style={{ color: "var(--text-primary)" }}>
                            {ms.display_name}
                          </span>
                          <span className="ml-2 font-mono text-[11px]" style={{ color: "var(--text-muted)" }}>
                            {ms.modality.toUpperCase()} · w={ms.weight.toFixed(2)} · {ms.latency_ms}ms · {ms.device}
                          </span>
                        </div>
                        <span className="font-mono font-semibold" style={{ color: barColor }}>
                          {ms.error ? "ERROR" : `${pct}% fake (${ms.predicted_label})`}
                        </span>
                      </div>
                      {!ms.error && (
                        <div
                          className="mt-1.5 h-2 w-full overflow-hidden rounded-full"
                          style={{ background: "var(--border-subtle)" }}
                          aria-hidden="true"
                        >
                          <div
                            className="h-full rounded-full transition-all duration-300"
                            style={{ width: `${Math.max(2, pct)}%`, background: barColor }}
                          />
                        </div>
                      )}
                      {ms.error && (
                        <p className="mt-1 text-[11px]" style={{ color: "var(--tone-danger)" }}>
                          {ms.error}
                        </p>
                      )}
                    </div>
                  );
                })}
              </div>
            </div>
          )}

          {Object.keys(analysis.fusion_breakdown).length > 0 && (
            <div className="flex flex-wrap items-center gap-2 pt-1 text-xs">
              <span className="inline-flex items-center gap-1 font-medium" style={{ color: "var(--text-muted)" }}>
                <Fingerprint size={13} aria-hidden="true" />
                Signal fusion weights:
              </span>
              {Object.entries(analysis.fusion_breakdown).map(([label, w]) => (
                <span
                  key={label}
                  className="rounded-md border px-2 py-0.5 font-mono text-[11px]"
                  style={{
                    borderColor: "var(--border-subtle)",
                    background: "var(--bg-subtle)",
                    color: "var(--text-secondary)",
                  }}
                >
                  {label}: {Math.round(w * 100)}%
                </span>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
