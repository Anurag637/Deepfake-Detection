import {
  AlertTriangle,
  HelpCircle,
  ShieldAlert,
  ShieldCheck,
} from "lucide-react";
import type { VerdictType } from "../types/api";
import { verdictTone } from "../lib/format";

export function VerdictBadge({ verdict }: { verdict: VerdictType | string }) {
  const tone = verdictTone(verdict);
  const Icon =
    verdict === "Authentic"
      ? ShieldCheck
      : verdict === "Suspicious"
        ? AlertTriangle
        : verdict === "Inconclusive"
          ? HelpCircle
          : ShieldAlert;

  return (
    <span className={`badge-base ${tone.badgeClass}`}>
      <Icon size={13} aria-hidden="true" />
      <span>{tone.label}</span>
    </span>
  );
}
