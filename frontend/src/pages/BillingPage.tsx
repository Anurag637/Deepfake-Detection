import { useEffect, useState } from "react";
import { Check, CreditCard, Sparkles } from "lucide-react";
import { api } from "../lib/api";
import type { AnalyticsOverviewResponse, PlanType, UserProfile } from "../types/api";

interface BillingPageProps {
  user: UserProfile | null;
  onUserUpdated: (user: UserProfile) => void;
  onRequireAuth: () => void;
}

const PLANS: Array<{
  id: PlanType;
  name: string;
  price: string;
  quota: string;
  features: string[];
}> = [
  {
    id: "free",
    name: "Starter",
    price: "$0 / mo",
    quota: "50 scans / month",
    features: ["Image, video & audio ensemble", "ELA, FFT & saliency maps", "PDF & JSON reports"],
  },
  {
    id: "pro",
    name: "Pro Studio",
    price: "$29 / mo (Sandbox)",
    quota: "1,000 scans / month",
    features: ["Everything in Starter", "Scoped vl_live_ API keys", "Batch scanning & live analytics"],
  },
  {
    id: "enterprise",
    name: "Enterprise",
    price: "Custom (Sandbox)",
    quota: "25,000 scans / month",
    features: ["Air-gapped CUDA Docker", "Custom timm training CLI", "Audit-ready SHA-256 chain"],
  },
];

export function BillingPage({ user, onUserUpdated, onRequireAuth }: BillingPageProps) {
  const [overview, setOverview] = useState<AnalyticsOverviewResponse | null>(null);
  const [busyPlan, setBusyPlan] = useState<PlanType | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  useEffect(() => {
    void api.analyticsOverview(30).then(setOverview).catch(() => {});
  }, [user]);

  if (!user) {
    return (
      <div className="surface-card space-y-3 p-8 text-center">
        <CreditCard size={28} className="mx-auto" style={{ color: "var(--accent)" }} aria-hidden="true" />
        <h1 id="main-heading" tabIndex={-1} className="text-xl font-bold">
          Sign in to view workspace usage &amp; plans
        </h1>
        <p className="mx-auto max-w-md text-sm" style={{ color: "var(--text-secondary)" }}>
          Test real monthly quota enforcement and switch between Starter, Pro Studio, and Enterprise sandbox tiers.
        </p>
        <button type="button" className="btn-primary" onClick={onRequireAuth}>
          Sign In / Launch Demo Workspace
        </button>
      </div>
    );
  }

  const usedPct = Math.min(
    100,
    Math.round((user.scans_this_month / Math.max(1, user.monthly_scan_quota)) * 100)
  );

  const selectPlan = async (plan: PlanType) => {
    setBusyPlan(plan);
    setNotice(null);
    try {
      const updated = await api.switchPlan(plan);
      onUserUpdated(updated);
      setOverview(await api.analyticsOverview(30));
      setNotice(`Workspace switched to ${plan.toUpperCase()} sandbox tier (${updated.monthly_scan_quota.toLocaleString()} scans/month).`);
    } finally {
      setBusyPlan(null);
    }
  };

  return (
    <div className="space-y-6">
      <header>
        <h1 id="main-heading" tabIndex={-1} className="text-2xl font-bold">
          Usage &amp; Workspace Plans
        </h1>
        <p className="mt-1 text-sm" style={{ color: "var(--text-secondary)" }}>
          Monitor monthly forensic scan consumption. Plan switching operates in <strong>local sandbox mode</strong> (no payment cards or billing charges).
        </p>
      </header>

      {notice && (
        <div role="status" className="inline-flex items-center gap-2 rounded-lg border px-4 py-2 text-sm font-medium" style={{ borderColor: "var(--tone-safe)", background: "var(--tone-safe-soft)", color: "var(--tone-safe)" }}>
          <Check size={15} aria-hidden="true" />
          {notice}
        </div>
      )}

      {/* Usage Meter */}
      <section className="surface-card space-y-4 p-5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <p className="text-xs font-semibold uppercase tracking-wider" style={{ color: "var(--text-muted)" }}>
              Current Billing Cycle Usage
            </p>
            <p className="mt-1 font-mono text-2xl font-bold">
              {user.scans_this_month.toLocaleString()} / {user.monthly_scan_quota.toLocaleString()} scans
            </p>
          </div>
          <span className="badge-base badge-info uppercase">{user.plan} Tier</span>
        </div>

        <progress className="vl-progress" aria-label="Monthly usage" value={usedPct} max={100} />

        {overview && Object.keys(overview.by_media_type).length > 0 && (
          <div className="flex flex-wrap gap-2 pt-1 text-xs">
            {Object.entries(overview.by_media_type).map(([m, c]) => (
              <span key={m} className="surface-subtle px-3 py-1 font-mono">
                {m.toUpperCase()}: {c}
              </span>
            ))}
          </div>
        )}
      </section>

      {/* Plan Cards */}
      <div className="grid gap-4 lg:grid-cols-3">
        {PLANS.map((p) => {
          const isCurrent = user.plan === p.id;
          return (
            <div
              key={p.id}
              className="surface-card flex flex-col justify-between p-5"
              style={isCurrent ? { borderColor: "var(--accent)", borderWidth: "2px" } : undefined}
            >
              <div>
                <div className="flex items-center justify-between">
                  <h2 className="text-lg font-bold">{p.name}</h2>
                  {isCurrent && (
                    <span className="badge-base badge-safe">
                      <Sparkles size={12} aria-hidden="true" />
                      Active
                    </span>
                  )}
                </div>
                <p className="mt-2 font-mono text-xl font-bold">{p.price}</p>
                <p className="text-xs" style={{ color: "var(--text-muted)" }}>
                  {p.quota}
                </p>
                <ul className="mt-4 space-y-2 text-xs">
                  {p.features.map((f) => (
                    <li key={f} className="flex items-center gap-2">
                      <Check size={14} style={{ color: "var(--tone-safe)" }} aria-hidden="true" />
                      <span>{f}</span>
                    </li>
                  ))}
                </ul>
              </div>
              <button
                type="button"
                disabled={isCurrent || busyPlan !== null}
                onClick={() => selectPlan(p.id)}
                className={`${isCurrent ? "btn-ghost" : "btn-primary"} mt-5 w-full justify-center`}
              >
                {isCurrent ? "Current Plan" : busyPlan === p.id ? "Switching…" : `Switch to ${p.name}`}
              </button>
            </div>
          );
        })}
      </div>
    </div>
  );
}
