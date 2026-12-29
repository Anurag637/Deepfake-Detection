import { ExternalLink } from "lucide-react";
import { BACKEND_DEFAULTS } from "../../lib/constants";
import { CodeTabs } from "../../components/forensics/CodeTabs";

const SECTIONS = [
  { id: "auth", label: "Authentication" },
  { id: "endpoints", label: "Endpoints" },
  { id: "errors", label: "Errors" },
  { id: "rate-limits", label: "Rate limits" },
];

const ENDPOINTS = [
  {
    method: "POST",
    path: "/api/v1/analyze/image",
    summary: `Synchronous image inspection (${BACKEND_DEFAULTS.allowedImageExtensions.join(", ")}, max ${BACKEND_DEFAULTS.maxImageMb} MB). Returns the full AnalysisResponse JSON.`,
  },
  {
    method: "POST",
    path: "/api/v1/analyze/video",
    summary: `Starts an async video + embedded audio job (${BACKEND_DEFAULTS.allowedVideoExtensions.join(", ")}, max ${BACKEND_DEFAULTS.maxVideoMb} MB). Returns job_id to poll.`,
  },
  {
    method: "POST",
    path: "/api/v1/analyze/audio",
    summary: `Starts an async audio spoof job (${BACKEND_DEFAULTS.allowedAudioExtensions.join(", ")}, max ${BACKEND_DEFAULTS.maxAudioMb} MB). Returns job_id to poll.`,
  },
  {
    method: "GET",
    path: "/api/v1/jobs/{job_id}",
    summary: "Returns queued, running, completed, or failed status with progress percentage, stage text, and final result when complete.",
  },
  {
    method: "GET",
    path: "/api/v1/history",
    summary: "Lists paginated analysis summaries owned by the authenticated user (page, page_size up to 100).",
  },
];

const ERRORS = [
  { code: "400", meaning: "Unsupported file extension, empty upload, or invalid image bytes." },
  { code: "401", meaning: "Missing, invalid, or revoked API key or session token." },
  { code: "404", meaning: "Job or analysis record not found (or owned by another account)." },
  { code: "413", meaning: "File exceeds configured MB limit or pixel safety limit." },
  { code: "429", meaning: "Per-IP rate limit exceeded or monthly workspace scan quota reached." },
  { code: "500", meaning: "Model loading or inference failure. Check server logs for details." },
];

export function ApiDocsPage() {
  const origin = typeof window !== "undefined" ? window.location.origin : "http://127.0.0.1:8000";

  return (
    <div className="mx-auto px-6 py-12 space-y-8" style={{ maxInlineSize: "var(--content-max)" }}>
      <header className="flex flex-wrap items-end justify-between gap-4">
        <div className="space-y-2">
          <h1 className="vl-page-title">API documentation</h1>
          <p className="vl-marketing-body">
            Reference for the versioned <code className="vl-mono text-[15px]">/api/v1/*</code> REST endpoints.
          </p>
        </div>
        <a href="/docs" target="_blank" rel="noreferrer" className="vl-btn vl-btn-secondary">
          Interactive OpenAPI (/docs)
          <ExternalLink size={14} aria-hidden="true" />
        </a>
      </header>

      <div className="vl-docs-grid">
        {/* Left menu */}
        <nav aria-label="API documentation sections" className="vl-docs-aside space-y-1">
          {SECTIONS.map((s) => (
            <a
              key={s.id}
              href={`#${s.id}`}
              className="block rounded-[6px] px-3 py-1.5 text-[14px] vl-muted no-underline hover:underline"
            >
              {s.label}
            </a>
          ))}
        </nav>

        {/* Center content */}
        <div className="space-y-10 min-w-0">
          <section id="auth" className="space-y-3">
            <h2 className="vl-section-title">Authentication</h2>
            <p className="text-[15px] vl-muted">
              Every <code className="vl-mono">/api/v1/*</code> endpoint requires a valid workspace API key (<code className="vl-mono">vl_live_...</code>) or session JWT. Pass the key in either header:
            </p>
            <ul className="m-0 list-disc space-y-1 pl-5 text-[14px] vl-mono">
              <li>Authorization: Bearer vl_live_your_key</li>
              <li>X-API-Key: vl_live_your_key</li>
            </ul>
            <p className="text-[14px] vl-muted">
              API keys currently carry full workspace access (per-key scopes are not yet implemented in the backend).
            </p>
          </section>

          <section id="endpoints" className="space-y-4">
            <h2 className="vl-section-title">Endpoints</h2>
            <div className="vl-panel overflow-hidden">
              <ul className="m-0 list-none divide-y p-0" style={{ borderColor: "var(--border)" }}>
                {ENDPOINTS.map((ep) => (
                  <li key={ep.path} className="space-y-1.5 p-4">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="vl-badge vl-badge-accent vl-mono text-[12px]">{ep.method}</span>
                      <code className="vl-mono text-[14px] font-medium">{ep.path}</code>
                    </div>
                    <p className="text-[14px] vl-muted">{ep.summary}</p>
                  </li>
                ))}
              </ul>
            </div>
          </section>

          <section id="errors" className="space-y-3">
            <h2 className="vl-section-title">Errors</h2>
            <p className="text-[15px] vl-muted">
              Errors return standard HTTP status codes with a JSON object containing a <code className="vl-mono">detail</code> string.
            </p>
            <div className="vl-panel overflow-hidden">
              <div className="vl-table-wrap">
                <table className="vl-table">
                  <caption className="visually-hidden">API HTTP error codes</caption>
                  <thead>
                    <tr>
                      <th scope="col">Status</th>
                      <th scope="col">Meaning</th>
                    </tr>
                  </thead>
                  <tbody>
                    {ERRORS.map((err) => (
                      <tr key={err.code}>
                        <th scope="row" className="vl-mono font-medium">{err.code}</th>
                        <td data-label="Meaning" className="vl-muted">{err.meaning}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </section>

          <section id="rate-limits" className="space-y-3">
            <h2 className="vl-section-title">Rate limits and quotas</h2>
            <p className="text-[15px] vl-muted">
              Default sliding-window IP limits in <code className="vl-mono">backend/app/core/config.py</code>:
            </p>
            <ul className="m-0 list-disc space-y-1 pl-5 text-[15px] vl-muted">
              <li>Analysis endpoints: {BACKEND_DEFAULTS.rateLimitAnalyzePerMin} requests / minute per IP (returns <code className="vl-mono">429</code> with <code className="vl-mono">Retry-After</code> header).</li>
              <li>Auth endpoints: {BACKEND_DEFAULTS.rateLimitAuthPerMin} requests / minute per IP.</li>
              <li>Monthly scan quotas reset on the 1st of each UTC month: Starter {BACKEND_DEFAULTS.planQuotas.free}, Pro {BACKEND_DEFAULTS.planQuotas.pro.toLocaleString()}, Enterprise {BACKEND_DEFAULTS.planQuotas.enterprise.toLocaleString()}.</li>
            </ul>
          </section>
        </div>

        {/* Right code column */}
        <aside className="vl-docs-aside space-y-4">
          <CodeTabs
            title="Image analysis"
            snippets={{
              curl: `curl -X POST ${origin}/api/v1/analyze/image \\
  -H "Authorization: Bearer vl_live_your_key" \\
  -F "file=@sample.jpg"`,
              python: `import requests

r = requests.post(
    "${origin}/api/v1/analyze/image",
    headers={"Authorization": "Bearer vl_live_your_key"},
    files={"file": open("sample.jpg", "rb")},
)
r.raise_for_status()
print(r.json()["verdict"], r.json()["fake_probability"])`,
              js: `const form = new FormData();
form.append("file", fileInput.files[0]);

const r = await fetch("${origin}/api/v1/analyze/image", {
  method: "POST",
  headers: { Authorization: "Bearer vl_live_your_key" },
  body: form,
});
console.log(await r.json());`,
            }}
          />

          <CodeTabs
            title="Poll async video/audio job"
            snippets={{
              curl: `curl -H "Authorization: Bearer vl_live_your_key" \\
  ${origin}/api/v1/jobs/<job_id>`,
              python: `import time, requests

headers = {"Authorization": "Bearer vl_live_your_key"}
while True:
    job = requests.get(f"${origin}/api/v1/jobs/{job_id}", headers=headers).json()
    if job["status"] in ("completed", "failed"):
        print(job)
        break
    time.sleep(0.8)`,
              js: `const headers = { Authorization: "Bearer vl_live_your_key" };
let job;
do {
  await new Promise((r) => setTimeout(r, 800));
  job = await (await fetch(\`${origin}/api/v1/jobs/\${jobId}\`, { headers })).json();
} while (job.status === "queued" || job.status === "running");`,
            }}
          />
        </aside>
      </div>
    </div>
  );
}
