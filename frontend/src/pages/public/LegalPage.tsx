import { AlertTriangle } from "lucide-react";
import { BACKEND_DEFAULTS, ESTIMATE_DISCLAIMER } from "../../lib/constants";

export function LegalPage({ doc }: { doc: "privacy" | "terms" }) {
  const isPrivacy = doc === "privacy";

  return (
    <article className="mx-auto max-w-3xl space-y-6 px-6 py-12">
      <div
        className="flex items-start gap-2.5 rounded-[6px] border px-4 py-3 text-[14px]"
        style={{ borderColor: "var(--uncertain)", background: "var(--uncertain-tint)" }}
      >
        <AlertTriangle
          size={16}
          className="mt-0.5 shrink-0"
          style={{ color: "var(--uncertain)" }}
          aria-hidden="true"
        />
        <p>
          <strong>Draft document — requires legal review.</strong> This template describes the current default software behavior and is not legal advice.
        </p>
      </div>

      <header className="space-y-2">
        <h1 className="vl-page-title">{isPrivacy ? "Privacy policy (draft)" : "Terms of use (draft)"}</h1>
        <p className="text-[14px] vl-muted">Last updated: December 29, 2026</p>
      </header>

      {isPrivacy ? (
        <div className="space-y-5 text-[15px] leading-relaxed vl-muted">
          <section className="space-y-2">
            <h2 className="vl-section-title">1. Data processed</h2>
            <p>
              When you register, the server stores your name, email address, bcrypt password hash, workspace plan, and usage counters in its local SQLite database. API keys are stored only as SHA-256 hashes with a short visible prefix.
            </p>
          </section>
          <section className="space-y-2">
            <h2 className="vl-section-title">2. Uploaded media and retention</h2>
            <p>{BACKEND_DEFAULTS.retentionSummary}</p>
            <p>
              When using the Live monitor, camera frames are analyzed on the server and still write resized image artifacts to <code className="vl-mono">data/artifacts/</code> even when not saved to Case History.
            </p>
          </section>
          <section className="space-y-2">
            <h2 className="vl-section-title">3. Third-party services</h2>
            <p>
              Media analysis runs on the host machine using locally cached open-weight models. First-time model downloads contact Hugging Face.
            </p>
          </section>
          <section className="space-y-2">
            <h2 className="vl-section-title">4. Deletion</h2>
            <p>
              You can delete individual saved analysis records from History, which removes their database row and artifact folder. Automated account deletion and bulk data export endpoints are not yet implemented.
            </p>
          </section>
        </div>
      ) : (
        <div className="space-y-5 text-[15px] leading-relaxed vl-muted">
          <section className="space-y-2">
            <h2 className="vl-section-title">1. Nature of verdicts</h2>
            <p>
              {ESTIMATE_DISCLAIMER} VeriLens AI must not be used as sole evidence for legal, employment, law-enforcement, or disciplinary decisions.
            </p>
          </section>
          <section className="space-y-2">
            <h2 className="vl-section-title">2. Sandbox plans</h2>
            <p>
              Workspace plans (Starter, Pro, Enterprise) are sandbox configurations used to test monthly quota enforcement. No payment is collected by this application.
            </p>
          </section>
          <section className="space-y-2">
            <h2 className="vl-section-title">3. Model licenses</h2>
            <p>
              Open-weight models loaded by the server carry their own upstream licenses, including CC-BY-NC-3.0 (non-commercial) for <code className="vl-mono">Organika/sdxl-detector</code>. Review the <a href="/models">Models</a> page before commercial use.
            </p>
          </section>
          <section className="space-y-2">
            <h2 className="vl-section-title">4. Software license</h2>
            <p>
              The VeriLens AI source code is released under the {BACKEND_DEFAULTS.licenseName} license without warranty of any kind.
            </p>
          </section>
        </div>
      )}
    </article>
  );
}
