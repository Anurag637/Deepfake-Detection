export type ScoreTone = "accent" | "fake" | "real" | "uncertain" | "neutral";

export interface ScoreBarProps {
  label: string;
  sublabel?: string;
  /** Value between 0 and 100 */
  value: number;
  tone?: ScoreTone;
  valueText?: string;
  error?: string | null;
}

export function ScoreBar({
  label,
  sublabel,
  value,
  tone = "neutral",
  valueText,
  error,
}: ScoreBarProps) {
  const clamped = Math.max(0, Math.min(100, value));
  const colorVar =
    tone === "fake"
      ? "var(--fake)"
      : tone === "real"
        ? "var(--real)"
        : tone === "uncertain"
          ? "var(--uncertain)"
          : tone === "accent"
            ? "var(--accent)"
            : "var(--muted)";

  return (
    <div className="space-y-1">
      <div className="flex items-baseline justify-between gap-2 text-[14px]">
        <div className="min-w-0">
          <span className="font-medium" style={{ color: "var(--text)" }}>
            {label}
          </span>
          {sublabel && (
            <span className="ml-2 text-[12px] vl-muted">{sublabel}</span>
          )}
        </div>
        <span className="vl-tabular shrink-0 text-[13px] font-medium" style={{ color: error ? "var(--muted)" : colorVar }}>
          {error ? "Failed" : (valueText ?? `${clamped.toFixed(0)}%`)}
        </span>
      </div>
      {error ? (
        <p className="text-[12px]" style={{ color: "var(--fake)" }}>
          {error}
        </p>
      ) : (
        <div
          role="img"
          aria-label={`${label}: ${valueText ?? `${clamped.toFixed(0)}%`}`}
          className="h-1.5 w-full overflow-hidden rounded-[6px]"
          style={{ background: "var(--bg)", border: "1px solid var(--border)" }}
        >
          <div
            className="h-full"
            style={{
              inlineSize: `${clamped === 0 ? 0 : Math.max(2, clamped)}%`,
              background: colorVar,
            }}
          />
        </div>
      )}
    </div>
  );
}
