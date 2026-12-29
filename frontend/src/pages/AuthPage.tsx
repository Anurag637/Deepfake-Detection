import { type FormEvent, useState } from "react";
import { ArrowLeft, Eye, EyeOff, Loader2, ShieldCheck, Sparkles } from "lucide-react";
import { api } from "../lib/api";
import type { UserProfile } from "../types/api";

interface AuthPageProps {
  initialMode: "login" | "signup";
  onSuccess: (user: UserProfile) => void;
  onBackHome: () => void;
}

export function AuthPage({ initialMode, onSuccess, onBackHome }: AuthPageProps) {
  const [mode, setMode] = useState<"login" | "signup">(initialMode);
  const [fullName, setFullName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [showPwd, setShowPwd] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const submit = async (e: FormEvent) => {
    e.preventDefault();
    setLoading(true);
    setError(null);
    try {
      const res =
        mode === "signup"
          ? await api.register({ full_name: fullName, email, password })
          : await api.login({ email, password });
      onSuccess(res.user);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Authentication failed.");
    } finally {
      setLoading(false);
    }
  };

  const tryDemo = async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await api.demoLogin();
      onSuccess(res.user);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not launch demo workspace.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="min-h-dvh lg:grid lg:grid-cols-2">
      {/* Left Brand Showcase */}
      <aside
        className="forensic-grid-bg hidden flex-col justify-between border-r p-10 lg:flex"
        style={{ background: "var(--bg-surface)", borderColor: "var(--border-subtle)" }}
      >
        <button
          type="button"
          onClick={onBackHome}
          className="inline-flex w-fit items-center gap-2 text-sm font-medium"
          style={{ color: "var(--text-secondary)", background: "none", border: 0, cursor: "pointer" }}
        >
          <ArrowLeft size={16} aria-hidden="true" />
          Back to VeriLens AI Home
        </button>

        <div className="space-y-5">
          <div className="flex items-center gap-3">
            <span
              className="flex h-11 w-11 items-center justify-center rounded-xl"
              style={{ background: "var(--accent)", color: "var(--accent-contrast)" }}
              aria-hidden="true"
            >
              <ShieldCheck size={24} />
            </span>
            <div>
              <p className="text-xl font-bold" style={{ fontFamily: "var(--font-display)" }}>
                VeriLens AI Cloud
              </p>
              <p className="font-mono text-xs" style={{ color: "var(--text-muted)" }}>
                LOCAL-FIRST SAAS FORENSICS
              </p>
            </div>
          </div>
          <h2 className="text-3xl font-bold leading-tight">
            One workspace for multimodal verification, API keys, and audit-ready evidence.
          </h2>
          <ul className="space-y-2.5 text-sm" style={{ color: "var(--text-secondary)" }}>
            <li>• Multi-model vision &amp; audio deepfake ensembles running on your GPU.</li>
            <li>• Private SQLite workspace with case history, notes, and SHA-256 digests.</li>
            <li>• Developer <code>vl_live_</code> API keys with real monthly quota metering.</li>
          </ul>
        </div>

        <p className="text-xs" style={{ color: "var(--text-muted)" }}>
          All authentication uses salted bcrypt hashes + signed HS256 tokens stored locally.
        </p>
      </aside>

      {/* Right Auth Form */}
      <main className="flex flex-col items-center justify-center p-6 sm:p-10">
        <div className="w-full max-w-md space-y-6">
          <div className="lg:hidden">
            <button type="button" onClick={onBackHome} className="btn-ghost text-xs">
              <ArrowLeft size={14} aria-hidden="true" />
              Home
            </button>
          </div>

          <div>
            <h1 className="text-2xl font-bold sm:text-3xl">
              {mode === "signup" ? "Create your workspace" : "Sign in to VeriLens AI"}
            </h1>
            <p className="mt-1.5 text-sm" style={{ color: "var(--text-secondary)" }}>
              {mode === "signup"
                ? "Free self-hosted Starter workspace includes 50 scans/month & API access."
                : "Access your forensic case history, API keys, and live dashboards."}
            </p>
          </div>

          <button
            type="button"
            onClick={tryDemo}
            disabled={loading}
            className="btn-ghost w-full justify-center py-2.5 font-semibold"
            style={{ borderColor: "var(--accent)", color: "var(--accent)" }}
          >
            <Sparkles size={15} aria-hidden="true" />
            Continue with 1-Click Demo Workspace (Pro Plan)
          </button>

          <div className="flex items-center gap-3 text-xs" style={{ color: "var(--text-muted)" }}>
            <span className="h-px flex-1" style={{ background: "var(--border-subtle)" }} />
            <span>OR USE EMAIL</span>
            <span className="h-px flex-1" style={{ background: "var(--border-subtle)" }} />
          </div>

          <form onSubmit={submit} className="surface-card space-y-4 p-6">
            {mode === "signup" && (
              <div className="space-y-1.5">
                <label htmlFor="auth-name" className="text-xs font-semibold">
                  Full name
                </label>
                <input
                  id="auth-name"
                  type="text"
                  required
                  autoComplete="name"
                  className="w-full"
                  placeholder="Anurag Pandey"
                  value={fullName}
                  onChange={(e) => setFullName(e.target.value)}
                />
              </div>
            )}

            <div className="space-y-1.5">
              <label htmlFor="auth-email" className="text-xs font-semibold">
                Email address
              </label>
              <input
                id="auth-email"
                type="text"
                inputMode="email"
                required
                autoComplete="email"
                className="w-full"
                placeholder="you@domain.com"
                value={email}
                onChange={(e) => setEmail(e.target.value)}
              />
            </div>

            <div className="space-y-1.5">
              <label htmlFor="auth-pwd" className="text-xs font-semibold">
                Password
              </label>
              <div className="relative">
                <input
                  id="auth-pwd"
                  type={showPwd ? "text" : "password"}
                  required
                  minLength={mode === "signup" ? 8 : 1}
                  autoComplete={mode === "signup" ? "new-password" : "current-password"}
                  className="w-full pr-10"
                  placeholder={mode === "signup" ? "At least 8 characters" : "Enter your password"}
                  style={{
                    background: "var(--bg-subtle)",
                    color: "var(--text-primary)",
                    border: "1px solid var(--border-subtle)",
                    borderRadius: "0.55rem",
                    padding: "0.45rem 2.4rem 0.45rem 0.7rem",
                    fontSize: "0.875rem",
                  }}
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                />
                <button
                  type="button"
                  aria-label={showPwd ? "Hide password" : "Show password"}
                  onClick={() => setShowPwd((v) => !v)}
                  className="absolute top-1/2 right-2 -translate-y-1/2 p-1"
                  style={{ color: "var(--text-muted)", background: "none", border: 0, cursor: "pointer" }}
                >
                  {showPwd ? <EyeOff size={16} aria-hidden="true" /> : <Eye size={16} aria-hidden="true" />}
                </button>
              </div>
            </div>

            {error && (
              <div
                role="alert"
                className="rounded-lg border px-3 py-2 text-xs font-medium"
                style={{
                  borderColor: "var(--tone-danger)",
                  background: "var(--tone-danger-soft)",
                  color: "var(--tone-danger)",
                }}
              >
                {error}
              </div>
            )}

            <button type="submit" disabled={loading} className="btn-primary w-full justify-center py-2.5">
              {loading && <Loader2 size={15} className="animate-spin" aria-hidden="true" />}
              {mode === "signup" ? "Create Account" : "Sign In"}
            </button>
          </form>

          <p className="text-center text-xs" style={{ color: "var(--text-secondary)" }}>
            {mode === "signup" ? "Already have an account? " : "New to VeriLens AI? "}
            <button
              type="button"
              onClick={() => {
                setMode(mode === "signup" ? "login" : "signup");
                setError(null);
              }}
              className="font-semibold underline"
              style={{ color: "var(--accent)", background: "none", border: 0, cursor: "pointer" }}
            >
              {mode === "signup" ? "Sign in" : "Create free account"}
            </button>
          </p>
        </div>
      </main>
    </div>
  );
}
