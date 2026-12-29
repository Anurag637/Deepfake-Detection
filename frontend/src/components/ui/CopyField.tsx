import { useRef, useState } from "react";
import { Check, Copy } from "lucide-react";
import { Button } from "./Button";

export interface CopyFieldProps {
  label?: string;
  value: string;
  copyLabel?: string;
  wrap?: boolean;
}

export function CopyField({ label, value, copyLabel = "Copy", wrap = true }: CopyFieldProps) {
  const [state, setState] = useState<"idle" | "copied" | "failed">("idle");
  const timerRef = useRef<number | null>(null);
  const lastStatus = useRef("");

  const handleCopy = async () => {
    if (timerRef.current !== null) window.clearTimeout(timerRef.current);
    try {
      await navigator.clipboard.writeText(value);
      setState("copied");
      lastStatus.current = lastStatus.current === "Copied" ? "Copied\u00A0" : "Copied";
    } catch {
      setState("failed");
      lastStatus.current = "Copy failed";
    }
    timerRef.current = window.setTimeout(() => setState("idle"), 2000);
  };

  return (
    <div className="vl-field">
      {label && <span className="vl-label">{label}</span>}
      <div
        className="flex items-center justify-between gap-3 rounded-[6px] border px-3 py-2"
        style={{ borderColor: "var(--border)", background: "var(--bg)" }}
      >
        <code
          className={`vl-mono min-w-0 flex-1 text-[13px] ${wrap ? "break-all" : "truncate"}`}
          style={{ color: "var(--text)" }}
        >
          {value}
        </code>
        <span className="vl-copy-wrap shrink-0">
          <Button variant="secondary" size="sm" onClick={handleCopy} aria-label={`${copyLabel} ${label ?? "value"}`}>
            {state === "copied" ? <Check size={14} aria-hidden="true" /> : <Copy size={14} aria-hidden="true" />}
            <span>{state === "copied" ? "Copied" : state === "failed" ? "Failed" : copyLabel}</span>
          </Button>
          <span className="visually-hidden" role="status">
            {state === "idle" ? "" : lastStatus.current}
          </span>
        </span>
      </div>
    </div>
  );
}
