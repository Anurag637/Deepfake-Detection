import type { RiskLevel, VerdictType } from "../types/api";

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
  return dt.toLocaleDateString(undefined, { month: "short", day: "numeric" });
}

export function verdictTone(verdict: VerdictType | string): {
  label: string;
  colorVar: string;
  badgeClass: string;
} {
  switch (verdict) {
    case "Authentic":
      return {
        label: "Authentic",
        colorVar: "var(--tone-safe)",
        badgeClass: "badge-safe",
      };
    case "Suspicious":
      return {
        label: "Suspicious",
        colorVar: "var(--tone-warn)",
        badgeClass: "badge-warn",
      };
    case "Inconclusive":
      return {
        label: "Inconclusive",
        colorVar: "var(--tone-info)",
        badgeClass: "badge-info",
      };
    default:
      return {
        label: "Likely Manipulated",
        colorVar: "var(--tone-danger)",
        badgeClass: "badge-danger",
      };
  }
}

export function riskColor(level: RiskLevel | string): string {
  switch (level) {
    case "low":
      return "var(--tone-safe)";
    case "moderate":
      return "var(--tone-warn)";
    case "high":
    case "critical":
      return "var(--tone-danger)";
    default:
      return "var(--tone-info)";
  }
}
