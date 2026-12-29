import type { ReactNode } from "react";
import { AlertCircle, CheckCircle2, HelpCircle, Info } from "lucide-react";

export type BadgeTone = "neutral" | "accent" | "fake" | "real" | "uncertain";

export interface BadgeProps {
  tone?: BadgeTone;
  icon?: ReactNode;
  children: ReactNode;
  className?: string;
}

export function Badge({ tone = "neutral", icon, children, className = "" }: BadgeProps) {
  const toneClass = tone === "neutral" ? "" : `vl-badge-${tone}`;
  const defaultIcon =
    icon !== undefined ? (
      icon
    ) : tone === "fake" ? (
      <AlertCircle size={13} aria-hidden="true" />
    ) : tone === "real" ? (
      <CheckCircle2 size={13} aria-hidden="true" />
    ) : tone === "uncertain" ? (
      <HelpCircle size={13} aria-hidden="true" />
    ) : tone === "accent" ? (
      <Info size={13} aria-hidden="true" />
    ) : null;

  return (
    <span className={`vl-badge ${toneClass} ${className}`.trim()}>
      {defaultIcon}
      <span>{children}</span>
    </span>
  );
}
