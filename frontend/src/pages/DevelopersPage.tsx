import { type FormEvent, useEffect, useRef, useState } from "react";
import { Check, Copy, ExternalLink, KeyRound, Plus, Trash2 } from "lucide-react";
import { api } from "../lib/api";
import type { ApiKeyCreatedResponse, ApiKeyResponse, UserProfile } from "../types/api";
import { formatRelativeTime } from "../lib/format";
import { ConfirmDialog } from "../components/ConfirmDialog";

interface DevelopersPageProps {
  user: UserProfile | null;
  onRequireAuth: () => void;
}

const ENDPOINTS = [
  { method: "POST", path: "/api/v1/analyze/image", desc: "Synchronous image deepfake ensemble + ELA/FFT/noise + saliency report." },
  { method: "POST", path: "/api/v1/analyze/video", desc: "Starts async video + embedded audio job; returns job_id." },
  { method: "POST", path: "/api/v1/analyze/audio", desc: "Starts async Wav2Vec2 voice spoof job; returns job_id." },
  { method: "GET", path: "/api/v1/jobs/{job_id}", desc: "Poll live stage progress and completed forensic dossier." },
  { method: "GET", path: "/api/v1/history", desc: "List paginated analyses owned by the authenticated key." },
];

export function DevelopersPage({ user, onRequireAuth }: DevelopersPageProps) {
  const [keys, setKeys] = useState<ApiKeyResponse[]>([]);
  const [newName, setNewName] = useState("");
  const [creating, setCreating] = useState(false);
  const [createdKey, setCreatedKey] = useState<ApiKeyCreatedResponse | null>(null);
  const [revokeTarget, setRevokeTarget] = useState<ApiKeyResponse | null>(null);
  const [copied, setCopied] = useState(false);
  const [lang, setLang] = useState<"curl" | "python" | "js">("curl");
  const [error, setError] = useState<string | null>(null);
  const dialogRef = useRef<HTMLDialogElement>(null);

  const loadKeys = async () => {
    if (!user) return;
    try {
      setKeys(await api.listApiKeys());
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not load API keys.");
    }
  };

  useEffect(() => {
    void loadKeys();
  }, [user]);

  useEffect(() => {
    const dlg = dialogRef.current;
    if (!dlg) return;
    if (createdKey && !dlg.open) dlg.showModal();
    if (!createdKey && dlg.open) dlg.close();
  }, [createdKey]);

  const handleCreate = async (e: FormEvent) => {
    e.preventDefault();
    if (!newName.trim()) return;
    setCreating(true);
    setError(null);
    try {
      const res = await api.createApiKey(newName.trim());
      setCreatedKey(res);
      setNewName("");
      await loadKeys();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Key creation failed.");
    } finally {
      setCreating(false);
    }
  };

  const handleRevoke = async () => {
    if (!revokeTarget) return;
    try {
      await api.revokeApiKey(revokeTarget.id);
      await loadKeys();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Revocation failed.");
    } finally {
      setRevokeTarget(null);
    }
  };

  const sampleKey = createdKey?.secret_key || "vl_live_your_api_key";
  const snippets = {
    curl: `curl -X POST ${window.location.origin}/api/v1/analyze/image \\
  -H "Authorization: Bearer ${sampleKey}" \\
  -F "file=@sample.jpg"`,
    python: `import requests

r = requests.post(
    "${window.location.origin}/api/v1/analyze/image",
    headers={"Authorization": "Bearer ${sampleKey}"},
    files={"file": open("sample.jpg", "rb")},
)
print(r.json()["verdict"], r.json()["authenticity_score"])`,
    js: `const form = new FormData();
form.append("file", fileInput.files[0]);

const res = await fetch("${window.location.origin}/api/v1/analyze/image", {
  method: "POST",
  headers: { Authorization: "Bearer ${sampleKey}" },
  body: form,
});
console.log(await res.json());`,
  };

  return (
    <div className="space-y-6">
      <header className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 id="main-heading" tabIndex={-1} className="text-2xl font-bold">
            Developer API &amp; Keys
          </h1>
          <p className="mt-1 text-sm" style={{ color: "var(--text-secondary)" }}>
            Generate scoped <code>vl_live_</code> API keys to integrate VeriLens AI verification into your apps, moderation queues, or CI pipelines.
          </p>
        </div>
        <a href="/docs" target="_blank" rel="noreferrer" className="btn-ghost">
          Interactive OpenAPI /docs <ExternalLink size={14} aria-hidden="true" />
        </a>
      </header>

      {!user ? (
        <section className="surface-card p-6 text-center space-y-3">
          <KeyRound size={28} className="mx-auto" style={{ color: "var(--accent)" }} aria-hidden="true" />
          <h2 className="text-lg font-semibold">Sign in to manage API keys</h2>
          <p className="mx-auto max-w-md text-sm" style={{ color: "var(--text-secondary)" }}>
            API keys are scoped to your personal workspace and metered against your monthly quota.
          </p>
          <button type="button" className="btn-primary" onClick={onRequireAuth}>
            Sign In / Launch Demo Workspace
          </button>
        </section>
      ) : (
        <section className="surface-card space-y-4 p-5">
          <form onSubmit={handleCreate} className="flex flex-wrap items-end gap-3">
            <div className="min-w-[220px] flex-1 space-y-1">
              <label htmlFor="api-key-name" className="text-xs font-semibold">
                New API Key Name
              </label>
              <input
                id="api-key-name"
                type="text"
                required
                minLength={2}
                maxLength={80}
                className="w-full"
                placeholder="e.g. Moderation Bot Production"
                value={newName}
                onChange={(e) => setNewName(e.target.value)}
              />
            </div>
            <button type="submit" disabled={creating} className="btn-primary">
              <Plus size={15} aria-hidden="true" />
              Create Secret Key
            </button>
          </form>

          {error && (
            <div role="alert" className="text-xs font-medium" style={{ color: "var(--tone-danger)" }}>
              {error}
            </div>
          )}

          <div className="vl-table-wrapper" tabIndex={0} role="region" aria-label="Workspace API keys">
            <table className="vl-table">
              <caption className="visually-hidden">API keys for your workspace</caption>
              <thead>
                <tr>
                  <th scope="col">Name</th>
                  <th scope="col">Prefix</th>
                  <th scope="col">Requests</th>
                  <th scope="col">Last Used</th>
                  <th scope="col">Status</th>
                  <th scope="col">Action</th>
                </tr>
              </thead>
              <tbody>
                {keys.length === 0 ? (
                  <tr>
                    <td colSpan={6} className="py-6 text-center text-xs" style={{ color: "var(--text-muted)" }}>
                      No API keys created yet. Generate your first key above.
                    </td>
                  </tr>
                ) : (
                  keys.map((k) => (
                    <tr key={k.id}>
                      <th scope="row" className="font-semibold">{k.name}</th>
                      <td data-label="Prefix" className="font-mono text-xs">{k.key_prefix}…</td>
                      <td data-label="Requests" className="font-mono text-xs">{k.request_count}</td>
                      <td data-label="Last Used" className="text-xs" style={{ color: "var(--text-muted)" }}>
                        {k.last_used_at ? formatRelativeTime(k.last_used_at) : "Never"}
                      </td>
                      <td data-label="Status">
                        <span className={`badge-base ${k.is_active ? "badge-safe" : "badge-danger"}`}>
                          {k.is_active ? "Active" : "Revoked"}
                        </span>
                      </td>
                      <td data-label="Action">
                        {k.is_active && (
                          <button
                            type="button"
                            className="btn-ghost p-1.5"
                            aria-label={`Revoke ${k.name}`}
                            onClick={() => setRevokeTarget(k)}
                          >
                            <Trash2 size={14} style={{ color: "var(--tone-danger)" }} aria-hidden="true" />
                          </button>
                        )}
                      </td>
                    </tr>
                  ))
                )}
              </tbody>
            </table>
          </div>
        </section>
      )}

      {/* Code Snippet + Endpoint Docs */}
      <div className="grid gap-5 lg:grid-cols-2">
        <section className="surface-card overflow-hidden">
          <div className="flex items-center justify-between border-b px-4 py-3" style={{ borderColor: "var(--border-subtle)" }}>
            <h2 className="text-sm font-semibold">Quick Start Example</h2>
            <div className="flex gap-1">
              {(["curl", "python", "js"] as const).map((k) => (
                <button
                  key={k}
                  type="button"
                  aria-pressed={lang === k}
                  onClick={() => setLang(k)}
                  className={lang === k ? "btn-primary py-1 px-2.5 text-xs" : "btn-ghost py-1 px-2.5 text-xs"}
                >
                  {k === "curl" ? "cURL" : k === "python" ? "Python" : "JS"}
                </button>
              ))}
            </div>
          </div>
          <pre
            className="overflow-x-auto p-4 font-mono text-xs leading-relaxed"
            style={{ background: "#060b14", color: "#e2e8f0", margin: 0 }}
          >
            <code>{snippets[lang]}</code>
          </pre>
        </section>

        <section className="surface-card p-5 space-y-3">
          <h2 className="text-sm font-semibold">Public API v1 Reference</h2>
          <ul className="space-y-2.5 text-xs">
            {ENDPOINTS.map((ep) => (
              <li key={ep.path} className="surface-subtle p-3">
                <div className="flex items-center gap-2">
                  <span className={`badge-base ${ep.method === "POST" ? "badge-info" : "badge-safe"} font-mono`}>
                    {ep.method}
                  </span>
                  <code className="font-mono font-semibold">{ep.path}</code>
                </div>
                <p className="mt-1" style={{ color: "var(--text-secondary)" }}>
                  {ep.desc}
                </p>
              </li>
            ))}
          </ul>
        </section>
      </div>

      {/* Once-only API key reveal dialog */}
      <dialog ref={dialogRef} aria-labelledby="key-modal-title" onClose={() => setCreatedKey(null)}>
        <div className="p-6 space-y-4">
          <h1 id="key-modal-title" className="text-lg font-bold">
            Save your secret API key
          </h1>
          <p className="text-xs leading-relaxed" style={{ color: "var(--tone-warn)" }}>
            For security, VeriLens stores only a SHA-256 hash. Copy this key now — it will not be shown again.
          </p>
          <div className="surface-subtle flex items-center justify-between gap-2 p-3">
            <code className="break-all font-mono text-xs">{createdKey?.secret_key}</code>
            <button
              type="button"
              className="btn-primary shrink-0 py-1.5 px-2.5 text-xs"
              onClick={async () => {
                if (!createdKey) return;
                await navigator.clipboard.writeText(createdKey.secret_key);
                setCopied(true);
                setTimeout(() => setCopied(false), 1800);
              }}
            >
              {copied ? <Check size={13} aria-hidden="true" /> : <Copy size={13} aria-hidden="true" />}
              {copied ? "Copied" : "Copy"}
            </button>
          </div>
          <form method="dialog" className="flex justify-end">
            <button type="submit" className="btn-primary" autoFocus>
              Done
            </button>
          </form>
        </div>
      </dialog>

      <ConfirmDialog
        open={Boolean(revokeTarget)}
        title="Revoke API key?"
        description={`Any integrations using "${revokeTarget?.name ?? ""}" (${revokeTarget?.key_prefix ?? ""}…) will immediately receive HTTP 401 errors.`}
        confirmLabel="Revoke Key"
        onConfirm={handleRevoke}
        onClose={() => setRevokeTarget(null)}
      />
    </div>
  );
}
