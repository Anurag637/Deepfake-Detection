import { useEffect, useState } from "react";
import { AlertTriangle, CreditCard } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { IS_HF_SPACE_MODE, api } from "../../lib/api";
import { BACKEND_DEFAULTS, SANDBOX_PLANS } from "../../lib/constants";
import { nextMonthResetDate } from "../../lib/format";
import { Link } from "../../lib/router";
import { useTheme } from "../../lib/theme";
import type { AnalyticsOverviewResponse, PlanType, UserProfile } from "../../types/api";
import {
  Badge,
  Button,
  EmptyState,
  ErrorState,
  Progress,
  Skeleton,
  useToast,
} from "../../components/ui";

export function UsagePage({
  user,
  onUserUpdated,
}: {
  user: UserProfile | null;
  onUserUpdated: (next: UserProfile) => void;
}) {
  const { resolved } = useTheme();
  const { toast } = useToast();
  const [overview, setOverview] = useState<AnalyticsOverviewResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [switching, setSwitching] = useState<PlanType | null>(null);

  const load = () => {
    if (!user) return;
    setError(null);
    api
      .analyticsOverview(30)
      .then(setOverview)
      .catch((err) => setError(err instanceof Error ? err.message : "Could not load usage."));
  };

  useEffect(() => {
    load();
  }, [user?.id]);

  if (IS_HF_SPACE_MODE) {
    return (
      <div className="vl-panel">
        <EmptyState
          icon={<CreditCard size={28} />}
          title="Powered by free Hugging Face ZeroGPU"
          description="ZeroGPU manages daily GPU quota automatically per visitor on Hugging Face. Sandbox plan switching is available when self-hosting the FastAPI backend."
          action={
            <a href={BACKEND_DEFAULTS.repoUrl} target="_blank" rel="noreferrer" className="vl-btn vl-btn-secondary">
              View self-hosting repo
            </a>
          }
        />
      </div>
    );
  }

  if (!user) {
    return (
      <div className="vl-panel">
        <EmptyState
          icon={<CreditCard size={28} />}
          title="Sign in to view usage and plans"
          description="Monitor monthly scan quotas and switch between sandbox tiers."
          action={
            <Link to="/login" className="vl-btn vl-btn-primary">
              Log in
            </Link>
          }
        />
      </div>
    );
  }

  const used = user.scans_this_month;
  const quota = Math.max(1, user.monthly_scan_quota);
  const pct = Math.min(100, Math.round((used / quota) * 100));
  const isBlocked = used >= quota;
  const isWarning = !isBlocked && pct >= 80;
  const tone = isBlocked ? "fake" : isWarning ? "uncertain" : "accent";

  const handleSwitch = async (plan: PlanType) => {
    setSwitching(plan);
    try {
      const updated = await api.switchPlan(plan);
      onUserUpdated(updated);
      const nextOv = await api.analyticsOverview(30);
      setOverview(nextOv);
      toast(`Switched to ${plan === "free" ? "Starter" : plan === "pro" ? "Pro" : "Enterprise"} sandbox plan.`, "real");
    } catch (err) {
      toast(err instanceof Error ? err.message : "Plan switch failed.", "fake");
    } finally {
      setSwitching(null);
    }
  };

  const axisColor = resolved === "dark" ? "#9AA8B6" : "#566573";
  const gridColor = resolved === "dark" ? "#2A343F" : "#D9DFE5";
  const barColor = resolved === "dark" ? "#7C93FF" : "#2447D8";
  const surfaceBg = resolved === "dark" ? "#171E26" : "#FFFFFF";
  const textCol = resolved === "dark" ? "#E8EDF2" : "#16202A";

  return (
    <div className="space-y-6">
      {isBlocked && (
        <div
          role="alert"
          className="flex items-start gap-2.5 rounded-[6px] border px-4 py-3 text-[14px]"
          style={{ borderColor: "var(--fake)", background: "var(--fake-tint)" }}
        >
          <AlertTriangle size={16} className="mt-0.5 shrink-0" style={{ color: "var(--fake)" }} aria-hidden="true" />
          <p>
            <strong>Monthly quota reached (100%).</strong> New analyses are blocked until{" "}
            {nextMonthResetDate()} or until you switch to a higher sandbox plan below.
          </p>
        </div>
      )}

      {isWarning && (
        <div
          role="status"
          className="flex items-start gap-2.5 rounded-[6px] border px-4 py-3 text-[14px]"
          style={{ borderColor: "var(--uncertain)", background: "var(--uncertain-tint)" }}
        >
          <AlertTriangle size={16} className="mt-0.5 shrink-0" style={{ color: "var(--uncertain)" }} aria-hidden="true" />
          <p>
            <strong>Approaching quota limit ({pct}% used).</strong> Only{" "}
            {(quota - used).toLocaleString()} scans remain before {nextMonthResetDate()}.
          </p>
        </div>
      )}

      {error && <ErrorState title="Could not load usage" message={error} onRetry={load} />}

      {/* Current plan & quota */}
      <section className="vl-panel p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <p className="text-[13px] vl-muted">Current sandbox plan</p>
            <p className="text-[20px] font-semibold">
              {user.plan === "free" ? "Starter" : user.plan === "pro" ? "Pro" : "Enterprise"}
            </p>
          </div>
          <div className="text-end text-[13px] vl-muted">
            <p>Resets {nextMonthResetDate()} (UTC)</p>
            <p>Calculated from start of UTC calendar month</p>
          </div>
        </div>

        <Progress
          label={`${used.toLocaleString()} of ${quota.toLocaleString()} monthly scans used`}
          value={used}
          max={quota}
          tone={tone}
          showValue
        />

        {overview && (
          <div className="flex flex-wrap gap-6 pt-2 text-[14px]">
            {(["image", "video", "audio"] as const).map((m) => (
              <div key={m}>
                <span className="vl-muted capitalize">{m}: </span>
                <span className="vl-tabular font-semibold">
                  {(overview.by_media_type[m] ?? 0).toLocaleString()}
                </span>
              </div>
            ))}
          </div>
        )}
      </section>

      {/* Daily usage chart */}
      <section className="vl-panel p-5 space-y-4">
        <h2 className="text-[16px] font-semibold">Daily usage (last 30 days)</h2>
        {!overview ? (
          <Skeleton height="220px" />
        ) : (
          <div className="h-[220px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={overview.daily_volume} margin={{ top: 8, right: 12, left: -20, bottom: 0 }}>
                <CartesianGrid stroke={gridColor} strokeDasharray="3 3" />
                <XAxis dataKey="date" tick={{ fill: axisColor, fontSize: 11 }} stroke={gridColor} />
                <YAxis allowDecimals={false} tick={{ fill: axisColor, fontSize: 12 }} stroke={gridColor} />
                <Tooltip
                  contentStyle={{
                    background: surfaceBg,
                    border: `1px solid ${gridColor}`,
                    borderRadius: "6px",
                    fontSize: "13px",
                    color: textCol,
                  }}
                />
                <Bar dataKey="scans" name="Scans" fill={barColor} radius={[4, 4, 0, 0]} isAnimationActive={false} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        )}
      </section>

      {/* Sandbox plan switcher */}
      <section className="space-y-3">
        <div className="space-y-1">
          <h2 className="text-[16px] font-semibold">Sandbox plan switcher</h2>
          <p className="text-[14px] vl-muted">
            Switch freely to test quota enforcement across tiers. No billing or payment forms exist.
          </p>
        </div>

        <div className="vl-panel overflow-hidden">
          <div className="vl-table-wrap">
            <table className="vl-table">
              <caption className="visually-hidden">Available sandbox plans</caption>
              <thead>
                <tr>
                  <th scope="col">Plan</th>
                  <th scope="col">Monthly quota</th>
                  <th scope="col">Billing</th>
                  <th scope="col">Status</th>
                  <th scope="col">Action</th>
                </tr>
              </thead>
              <tbody>
                {SANDBOX_PLANS.map((plan) => {
                  const isCurrent = user.plan === plan.id;
                  return (
                    <tr key={plan.id}>
                      <th scope="row" className="font-semibold">{plan.name}</th>
                      <td data-label="Monthly quota" className="vl-tabular">
                        {plan.monthlyQuota.toLocaleString()} scans
                      </td>
                      <td data-label="Billing" className="vl-muted">Sandbox ($0)</td>
                      <td data-label="Status">
                        {isCurrent ? <Badge tone="real">Active</Badge> : <span className="vl-muted">—</span>}
                      </td>
                      <td data-label="Action">
                        <Button
                          variant={isCurrent ? "secondary" : "primary"}
                          size="sm"
                          disabled={isCurrent || switching !== null}
                          loading={switching === plan.id}
                          onClick={() => void handleSwitch(plan.id)}
                        >
                          {isCurrent ? "Current" : `Switch to ${plan.name}`}
                        </Button>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      </section>
    </div>
  );
}
