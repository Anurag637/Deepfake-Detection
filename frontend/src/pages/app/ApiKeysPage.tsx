import { type FormEvent, useCallback, useEffect, useState } from "react";
import { AlertTriangle, KeyRound, Plus } from "lucide-react";
import { IS_HF_SPACE_MODE, api } from "../../lib/api";
import { BACKEND_DEFAULTS } from "../../lib/constants";
import { formatRelativeTime, formatShortDate } from "../../lib/format";
import { Link } from "../../lib/router";
import type { ApiKeyResponse, UserProfile } from "../../types/api";
import {
  Badge,
  Button,
  CopyField,
  EmptyState,
  ErrorState,
  Input,
  Modal,
  Table,
  useToast,
} from "../../components/ui";
import { CodeTabs } from "../../components/forensics/CodeTabs";

export function ApiKeysPage({ user }: { user: UserProfile | null }) {
  const { toast } = useToast();
  const [keys, setKeys] = useState<ApiKeyResponse[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const [createOpen, setCreateOpen] = useState(false);
  const [newName, setNewName] = useState("");
  const [nameError, setNameError] = useState<string | null>(null);
  const [creating, setCreating] = useState(false);

  const [revealedSecret, setRevealedSecret] = useState<string | null>(null);
  const [revokeTarget, setRevokeTarget] = useState<ApiKeyResponse | null>(null);
  const [revoking, setRevoking] = useState(false);

  const load = useCallback(() => {
    if (IS_HF_SPACE_MODE || !user) {
      setLoading(false);
      return;
    }
    setLoading(true);
    setError(null);
    api
      .listApiKeys()
      .then(setKeys)
      .catch((err) => setError(err instanceof Error ? err.message : "Could not load API keys."))
      .finally(() => setLoading(false));
  }, [user]);

  useEffect(() => {
    load();
  }, [load]);

  const handleCreate = async (e: FormEvent) => {
    e.preventDefault();
    const trimmed = newName.trim();
    if (trimmed.length < 2) {
      setNameError("Enter at least 2 characters.");
      return;
    }
    setNameError(null);
    setCreating(true);
    try {
      const created = await api.createApiKey(trimmed);
      setCreateOpen(false);
      setNewName("");
      setRevealedSecret(created.secret_key);
      load();
    } catch (err) {
      setNameError(err instanceof Error ? err.message : "Could not create key.");
    } finally {
      setCreating(false);
    }
  };

  const handleRevoke = async () => {
    if (!revokeTarget) return;
    setRevoking(true);
    try {
      await api.revokeApiKey(revokeTarget.id);
      toast(`Revoked key "${revokeTarget.name}".`, "real");
      setRevokeTarget(null);
      load();
    } catch (err) {
      toast(err instanceof Error ? err.message : "Could not revoke key.", "fake");
    } finally {
      setRevoking(false);
    }
  };

  if (IS_HF_SPACE_MODE) {
    return (
      <div className="vl-panel">
        <EmptyState
          icon={<KeyRound size={28} />}
          title="API keys require self-hosted FastAPI"
          description="Public ZeroGPU mode has no multi-user key database. You can call the ZeroGPU Space programmatically via gradio_client, or self-host the FastAPI backend for vl_live_ keys."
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
          icon={<KeyRound size={28} />}
          title="Sign in to manage API keys"
          description="API keys belong to a user workspace and count toward your monthly quota."
          action={
            <Link to="/login" className="vl-btn vl-btn-primary">
              Log in
            </Link>
          }
        />
      </div>
    );
  }

  const activePrefix =
    keys.find((k) => k.is_active)?.key_prefix ?? "vl_live_prefix";
  const origin = typeof window !== "undefined" ? window.location.origin : "http://127.0.0.1:8000";

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <p className="text-[14px] vl-muted">
          Keys authenticate requests to <code className="vl-mono">/api/v1/*</code>. Full keys are displayed only once at creation.
        </p>
        <Button variant="primary" onClick={() => setCreateOpen(true)}>
          <Plus size={15} aria-hidden="true" />
          Create key
        </Button>
      </div>

      {error && <ErrorState title="Could not load API keys" message={error} onRetry={load} />}

      <Table<ApiKeyResponse>
        caption="Workspace API keys"
        rows={keys}
        rowKey={(k) => k.id}
        loading={loading}
        empty={
          <EmptyState
            icon={<KeyRound size={26} />}
            title="No API keys yet"
            description="Create a key to integrate VeriLens AI with scripts or moderation workflows."
            action={
              <Button variant="primary" onClick={() => setCreateOpen(true)}>
                Create key
              </Button>
            }
          />
        }
        columns={[
          {
            id: "name",
            header: "Name",
            isRowHeader: true,
            render: (k) => <span className="font-medium">{k.name}</span>,
          },
          {
            id: "prefix",
            header: "Key prefix",
            render: (k) => <code className="vl-mono text-[13px]">{k.key_prefix}…</code>,
          },
          {
            id: "scopes",
            header: "Scopes",
            render: () => <span className="vl-muted">Full workspace</span>,
          },
          {
            id: "created",
            header: "Created",
            render: (k) => <span className="vl-muted">{formatShortDate(k.created_at)}</span>,
          },
          {
            id: "lastUsed",
            header: "Last used",
            render: (k) => (
              <span className="vl-muted">
                {k.last_used_at ? formatRelativeTime(k.last_used_at) : "Never"}
              </span>
            ),
          },
          {
            id: "status",
            header: "Status",
            render: (k) => (
              <Badge tone={k.is_active ? "real" : "fake"}>
                {k.is_active ? "Active" : "Revoked"}
              </Badge>
            ),
          },
          {
            id: "action",
            header: "Action",
            render: (k) =>
              k.is_active ? (
                <Button variant="danger" size="sm" onClick={() => setRevokeTarget(k)}>
                  Revoke
                </Button>
              ) : (
                <span className="text-[13px] vl-muted">—</span>
              ),
          },
        ]}
      />

      <p className="text-[12px] vl-muted">
        Per-key scopes are not yet implemented in the backend; every active key grants full workspace access to <code className="vl-mono">/api/v1/*</code>.
      </p>

      {/* Quick start using prefix only */}
      <section className="space-y-2">
        <h2 className="text-[16px] font-semibold">Quick start</h2>
        <p className="text-[14px] vl-muted">
          Example uses your key prefix only (<code className="vl-mono">{activePrefix}…</code>). Replace it with the secret saved when creating your key.
        </p>
        <CodeTabs
          title="POST /api/v1/analyze/image"
          snippets={{
            curl: `curl -X POST ${origin}/api/v1/analyze/image \\
  -H "Authorization: Bearer ${activePrefix}..." \\
  -F "file=@sample.jpg"`,
            python: `import requests

r = requests.post(
    "${origin}/api/v1/analyze/image",
    headers={"Authorization": "Bearer ${activePrefix}..."},
    files={"file": open("sample.jpg", "rb")},
)
print(r.json()["verdict"], r.json()["fake_probability"])`,
            js: `const form = new FormData();
form.append("file", fileInput.files[0]);

const r = await fetch("${origin}/api/v1/analyze/image", {
  method: "POST",
  headers: { Authorization: "Bearer ${activePrefix}..." },
  body: form,
});
console.log(await r.json());`,
          }}
        />
      </section>

      {/* Create key modal */}
      <Modal
        open={createOpen}
        title="Create API key"
        description="Give this key a descriptive label so you can identify and revoke it later."
        onClose={() => {
          setCreateOpen(false);
          setNameError(null);
        }}
        footer={
          <>
            <Button variant="secondary" onClick={() => setCreateOpen(false)}>
              Cancel
            </Button>
            <Button variant="primary" loading={creating} onClick={(e) => void handleCreate(e)}>
              Create key
            </Button>
          </>
        }
      >
        <form onSubmit={handleCreate} noValidate>
          <Input
            label="Key name"
            placeholder="e.g. Moderation worker"
            value={newName}
            maxLength={80}
            autoFocus
            onChange={(e) => {
              setNewName(e.target.value);
              setNameError(null);
            }}
            error={nameError || undefined}
          />
        </form>
      </Modal>

      {/* One-time reveal modal */}
      <Modal
        open={Boolean(revealedSecret)}
        title="Save your API key"
        onClose={() => setRevealedSecret(null)}
        footer={
          <Button variant="primary" onClick={() => setRevealedSecret(null)}>
            I have saved it
          </Button>
        }
      >
        <div className="space-y-4">
          <div
            className="flex items-start gap-2 rounded-[6px] border px-3 py-2.5 text-[13px]"
            style={{ borderColor: "var(--uncertain)", background: "var(--uncertain-tint)" }}
          >
            <AlertTriangle
              size={15}
              className="mt-0.5 shrink-0"
              style={{ color: "var(--uncertain)" }}
              aria-hidden="true"
            />
            <span>
              The server stores only a SHA-256 hash. Copy this key now — it will not be shown again after you close this dialog.
            </span>
          </div>
          {revealedSecret && (
            <CopyField label="Secret API key" value={revealedSecret} copyLabel="Copy key" />
          )}
        </div>
      </Modal>

      {/* Revoke confirmation modal */}
      <Modal
        open={Boolean(revokeTarget)}
        title="Revoke API key?"
        description={`Requests using "${revokeTarget?.name ?? ""}" (${revokeTarget?.key_prefix ?? ""}…) will immediately fail with HTTP 401.`}
        onClose={() => setRevokeTarget(null)}
        footer={
          <>
            <Button variant="secondary" onClick={() => setRevokeTarget(null)}>
              Cancel
            </Button>
            <Button variant="danger" loading={revoking} onClick={() => void handleRevoke()}>
              Revoke key
            </Button>
          </>
        }
      />
    </div>
  );
}
