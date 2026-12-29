import { type FormEvent, useState } from "react";
import { Eye, EyeOff } from "lucide-react";
import { IS_HF_SPACE_MODE, api } from "../../lib/api";
import { BACKEND_DEFAULTS } from "../../lib/constants";
import { Link } from "../../lib/router";
import type { UserProfile } from "../../types/api";
import { Button, Input } from "../../components/ui";

export interface AuthPageProps {
  mode: "login" | "signup";
  onSuccess: (user: UserProfile) => void;
}

export function AuthPage({ mode, onSuccess }: AuthPageProps) {
  const [fullName, setFullName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [showPwd, setShowPwd] = useState(false);
  const [loading, setLoading] = useState(false);
  const [demoLoading, setDemoLoading] = useState(false);
  const [fieldErrors, setFieldErrors] = useState<Record<string, string>>({});
  const [formError, setFormError] = useState<string | null>(null);

  const validate = () => {
    const errs: Record<string, string> = {};
    if (mode === "signup" && fullName.trim().length < 2) {
      errs.fullName = "Enter at least 2 characters.";
    }
    if (!/^[^@\s]+@[^@\s]+\.[^@\s]+$/.test(email.trim())) {
      errs.email = "Enter a valid email address.";
    }
    if (mode === "signup" && password.length < 8) {
      errs.password = "Use at least 8 characters.";
    } else if (mode === "login" && password.length === 0) {
      errs.password = "Enter your password.";
    }
    setFieldErrors(errs);
    return Object.keys(errs).length === 0;
  };

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    setFormError(null);
    if (!validate()) return;
    setLoading(true);
    try {
      const res =
        mode === "signup"
          ? await api.register({ full_name: fullName.trim(), email: email.trim(), password })
          : await api.login({ email: email.trim(), password });
      onSuccess(res.user);
    } catch (err) {
      setFormError(err instanceof Error ? err.message : "Authentication failed.");
    } finally {
      setLoading(false);
    }
  };

  const handleDemo = async () => {
    setFormError(null);
    setDemoLoading(true);
    try {
      const res = await api.demoLogin();
      onSuccess(res.user);
    } catch (err) {
      setFormError(err instanceof Error ? err.message : "Could not open demo workspace.");
    } finally {
      setDemoLoading(false);
    }
  };

  if (IS_HF_SPACE_MODE) {
    return (
      <div className="mx-auto flex max-w-md flex-col justify-center px-6 py-16">
        <div className="vl-panel p-6 sm:p-8 space-y-4">
          <h1 className="vl-page-title">No account needed</h1>
          <p className="text-[14px] vl-muted">
            This hosted web app connects directly to the public ZeroGPU Space. You can analyze images, video, and audio immediately without signing up.
          </p>
          <p className="text-[14px] vl-muted">
            Server accounts, API keys, and workspace quotas are available when you self-host the FastAPI backend from{" "}
            <a href={BACKEND_DEFAULTS.repoUrl} target="_blank" rel="noreferrer">
              GitHub
            </a>
            .
          </p>
          <Link to="/app/analyze" className="vl-btn vl-btn-primary w-full">
            Analyze a file
          </Link>
        </div>
      </div>
    );
  }

  return (
    <div className="mx-auto flex max-w-md flex-col justify-center px-6 py-16">
      <div className="vl-panel p-6 sm:p-8 space-y-6">
        <div className="space-y-1.5">
          <h1 className="vl-page-title">
            {mode === "signup" ? "Create account" : "Log in"}
          </h1>
          <p className="text-[14px] vl-muted">
            {mode === "signup"
              ? "Starter sandbox accounts include 50 scans per month and API key access."
              : "Access your saved analyses, API keys, and workspace settings."}
          </p>
        </div>

        <form onSubmit={handleSubmit} noValidate className="space-y-4">
          {mode === "signup" && (
            <Input
              label="Full name"
              type="text"
              autoComplete="name"
              value={fullName}
              onChange={(e) => {
                setFullName(e.target.value);
                setFieldErrors((prev) => ({ ...prev, fullName: "" }));
              }}
              error={fieldErrors.fullName || undefined}
            />
          )}

          <Input
            label="Email address"
            type="email"
            autoComplete="email"
            value={email}
            onChange={(e) => {
              setEmail(e.target.value);
              setFieldErrors((prev) => ({ ...prev, email: "" }));
            }}
            error={fieldErrors.email || undefined}
          />

          <Input
            label="Password"
            type={showPwd ? "text" : "password"}
            autoComplete={mode === "signup" ? "new-password" : "current-password"}
            hint={mode === "signup" ? "At least 8 characters." : undefined}
            value={password}
            onChange={(e) => {
              setPassword(e.target.value);
              setFieldErrors((prev) => ({ ...prev, password: "" }));
            }}
            error={fieldErrors.password || undefined}
            trailing={
              <Button
                variant="quiet"
                size="sm"
                iconOnly
                aria-label={showPwd ? "Hide password" : "Show password"}
                onClick={() => setShowPwd((v) => !v)}
              >
                {showPwd ? <EyeOff size={15} aria-hidden="true" /> : <Eye size={15} aria-hidden="true" />}
              </Button>
            }
          />

          {formError && (
            <p
              role="alert"
              className="rounded-[6px] border px-3 py-2 text-[14px]"
              style={{ borderColor: "var(--fake)", background: "var(--fake-tint)", color: "var(--fake)" }}
            >
              {formError}
            </p>
          )}

          <Button type="submit" variant="primary" className="w-full" loading={loading}>
            {mode === "signup" ? "Create free account" : "Log in"}
          </Button>
        </form>

        <div className="space-y-3 pt-2" style={{ borderBlockStart: "1px solid var(--border)" }}>
          <Button
            variant="secondary"
            className="w-full"
            loading={demoLoading}
            onClick={handleDemo}
          >
            Try demo workspace
          </Button>
          <p className="text-center text-[13px] vl-muted">
            {mode === "signup" ? "Already have an account? " : "Need an account? "}
            <Link to={mode === "signup" ? "/login" : "/signup"}>
              {mode === "signup" ? "Log in" : "Create free account"}
            </Link>
          </p>
        </div>
      </div>
    </div>
  );
}
