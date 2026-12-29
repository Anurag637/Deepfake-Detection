import { useEffect, useState } from "react";
import { AlertTriangle, ExternalLink } from "lucide-react";
import { api } from "../../lib/api";
import type { ModelInfoResponse } from "../../types/api";
import { Badge, ErrorState, Skeleton, Table } from "../../components/ui";

const NON_COMMERCIAL_RE = /nc|non-commercial/i;

export function ModelsPage() {
  const [models, setModels] = useState<ModelInfoResponse[] | null>(null);
  const [error, setError] = useState<string | null>(null);

  const load = () => {
    setError(null);
    setModels(null);
    api
      .listModels()
      .then(setModels)
      .catch((err) => setError(err instanceof Error ? err.message : "Could not load models."));
  };

  useEffect(() => {
    load();
  }, []);

  const totalCount = models?.length ?? 0;
  const imageCount = models?.filter((m) => m.modality === "image").length ?? 0;
  const audioCount = models?.filter((m) => m.modality === "audio").length ?? 0;
  const activeCount = models?.filter((m) => m.enabled).length ?? 0;
  const nonCommercialCount =
    models?.filter((m) => NON_COMMERCIAL_RE.test(m.license)).length ?? 0;

  return (
    <div className="mx-auto space-y-8 px-6 py-12" style={{ maxInlineSize: "var(--content-max)" }}>
      <header className="max-w-3xl space-y-3">
        <h1 className="vl-page-title">Model registry</h1>
        <p className="vl-marketing-body">
          Live list loaded directly from <code className="vl-mono text-[15px]">GET /api/models</code>. Counts below are computed from the server registry.
        </p>
      </header>

      {error && <ErrorState title="Could not load model registry" message={error} onRetry={load} />}

      {!models && !error && (
        <div className="vl-panel p-6 space-y-3">
          <Skeleton height="24px" width="240px" />
          <Skeleton height="44px" />
          <Skeleton height="44px" />
          <Skeleton height="44px" />
        </div>
      )}

      {models && (
        <>
          {/* Computed summary strip */}
          <div className="vl-panel flex flex-wrap divide-y sm:divide-x sm:divide-y-0" style={{ borderColor: "var(--border)" }}>
            {[
              { label: "Total registered", value: totalCount },
              { label: "Vision models", value: imageCount },
              { label: "Audio models", value: audioCount },
              { label: "Currently enabled", value: activeCount },
              { label: "Non-commercial license", value: nonCommercialCount },
            ].map((item) => (
              <div key={item.label} className="flex-1 min-w-[140px] px-5 py-4">
                <p className="text-[13px] vl-muted">{item.label}</p>
                <p className="vl-tabular mt-1 text-[20px] font-semibold">{item.value}</p>
              </div>
            ))}
          </div>

          {nonCommercialCount > 0 && (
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
                <strong>License notice:</strong> {nonCommercialCount} model in this registry uses a non-commercial license (flagged below). Disable it in workspace Settings before commercial deployment.
              </p>
            </div>
          )}

          <Table<ModelInfoResponse>
            caption="Registered pretrained detection models"
            rows={models}
            rowKey={(m) => m.key}
            columns={[
              {
                id: "name",
                header: "Model",
                isRowHeader: true,
                render: (m) => (
                  <div className="space-y-0.5">
                    <div className="flex items-center gap-2">
                      <span className="font-medium">{m.display_name}</span>
                      <a
                        href={m.source_url}
                        target="_blank"
                        rel="noreferrer"
                        aria-label={`Model card for ${m.display_name}`}
                        className="vl-muted"
                      >
                        <ExternalLink size={13} aria-hidden="true" />
                      </a>
                    </div>
                    <p className="vl-mono text-[12px] vl-muted">{m.hf_id}</p>
                    {m.caveat && <p className="text-[12px] vl-muted">{m.caveat}</p>}
                  </div>
                ),
              },
              {
                id: "type",
                header: "Type",
                render: (m) => (m.modality === "image" ? "Image / video" : "Audio"),
              },
              {
                id: "architecture",
                header: "Architecture",
                render: (m) => m.architecture,
              },
              {
                id: "size",
                header: "Size",
                render: (m) => <span className="vl-tabular">{m.size_mb.toFixed(1)} MB</span>,
              },
              {
                id: "license",
                header: "License",
                render: (m) => {
                  const isNc = NON_COMMERCIAL_RE.test(m.license);
                  return (
                    <Badge tone={isNc ? "uncertain" : "neutral"}>
                      {isNc ? `${m.license} (non-commercial)` : m.license}
                    </Badge>
                  );
                },
              },
              {
                id: "status",
                header: "State",
                render: (m) => (
                  <Badge tone={m.enabled ? "accent" : "neutral"}>
                    {m.enabled ? "Enabled" : "Optional / off"}
                  </Badge>
                ),
              },
            ]}
          />

          <p className="text-[13px] vl-muted">
            Note: the backend API currently returns current workspace state (<code className="vl-mono">enabled</code>) rather than factory default (<code className="vl-mono">default_enabled</code>), so the State column reflects what is currently enabled on this server.
          </p>
        </>
      )}
    </div>
  );
}
