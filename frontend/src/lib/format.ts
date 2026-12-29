import type { VerdictType } from "../types/api";

export function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return "0 B";
  const units = ["B", "KB", "MB", "GB"];
  const idx = Math.min(units.length - 1, Math.floor(Math.log(bytes) / Math.log(1024)));
  return `${(bytes / 1024 ** idx).toFixed(idx === 0 ? 0 : 1)} ${units[idx]}`;
}

export function formatDuration(sec: number | null | undefined): string {
  if (!sec || !Number.isFinite(sec)) return "—";
  const m = Math.floor(sec / 60);
  const s = sec % 60;
  return m > 0 ? `${m}m ${s.toFixed(0)}s` : `${s.toFixed(1)}s`;
}

export function formatRelativeTime(iso: string): string {
  const dt = new Date(iso);
  const diffSec = Math.max(0, (Date.now() - dt.getTime()) / 1000);
  if (diffSec < 60) return "just now";
  if (diffSec < 3600) return `${Math.floor(diffSec / 60)}m ago`;
  if (diffSec < 86400) return `${Math.floor(diffSec / 3600)}h ago`;
  return dt.toLocaleDateString(undefined, { month: "short", day: "numeric", year: "numeric" });
}

export function formatShortDate(iso: string): string {
  return new Date(iso).toLocaleDateString(undefined, {
    month: "short",
    day: "numeric",
    year: "numeric",
  });
}

export function nextMonthResetDate(): string {
  const now = new Date();
  const next = new Date(Date.UTC(now.getUTCFullYear(), now.getUTCMonth() + 1, 1));
  return next.toLocaleDateString(undefined, {
    month: "long",
    day: "numeric",
    year: "numeric",
    timeZone: "UTC",
  });
}

export type VerdictTone = "fake" | "real" | "uncertain";

/**
 * Maps backend verdict strings (unchanged API contract) to calm, honest
 * sentence-case display labels and AGENTS.md result tokens.
 */
export function verdictMeta(verdict: VerdictType | string): {
  label: string;
  tone: VerdictTone;
  colorVar: string;
} {
  switch (verdict) {
    case "Authentic":
      return { label: "Likely real", tone: "real", colorVar: "var(--real)" };
    case "Likely Manipulated":
      return { label: "Likely fake", tone: "fake", colorVar: "var(--fake)" };
    case "Suspicious":
      return { label: "Uncertain (elevated risk)", tone: "uncertain", colorVar: "var(--uncertain)" };
    case "Inconclusive":
    default:
      return { label: "Uncertain", tone: "uncertain", colorVar: "var(--uncertain)" };
  }
}

export function riskLabelFromScore(fakeProbability: number): {
  label: string;
  tone: VerdictTone;
} {
  if (fakeProbability >= 0.55) return { label: "Likely fake", tone: "fake" };
  if (fakeProbability >= 0.35) return { label: "Uncertain", tone: "uncertain" };
  return { label: "Likely real", tone: "real" };
}
