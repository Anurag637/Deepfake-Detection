export interface ProgressProps {
  label: string;
  value?: number;
  max?: number;
  tone?: "accent" | "fake" | "real" | "uncertain";
  showValue?: boolean;
  className?: string;
}

export function Progress({
  label,
  value,
  max = 100,
  tone = "accent",
  showValue = false,
  className = "",
}: ProgressProps) {
  const pct =
    value !== undefined && max > 0 ? Math.max(0, Math.min(100, Math.round((value / max) * 100))) : null;

  return (
    <div className={`space-y-1.5 ${className}`.trim()}>
      {(showValue || label) && (
        <div className="flex items-center justify-between gap-2 text-[13px]">
          <span className="vl-muted">{label}</span>
          {showValue && (
            <span className="vl-tabular font-medium">
              {pct !== null ? `${pct}%` : "Working"}
            </span>
          )}
        </div>
      )}
      <progress
        className="vl-progress"
        aria-label={label}
        data-tone={tone}
        {...(value !== undefined ? { value: Math.max(0, Math.min(max, value)), max } : {})}
      />
    </div>
  );
}
