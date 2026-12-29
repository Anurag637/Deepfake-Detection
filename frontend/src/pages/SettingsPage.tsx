import { useEffect, useState } from "react";
import { Check, RotateCcw, Save } from "lucide-react";
import { api } from "../lib/api";
import type { ModelInfoResponse, SettingsPayload } from "../types/api";

export function SettingsPage() {
  const [settings, setSettings] = useState<SettingsPayload | null>(null);
  const [models, setModels] = useState<ModelInfoResponse[]>([]);
  const [saving, setSaving] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    void (async () => {
      try {
        const [s, m] = await Promise.all([api.getSettings(), api.listModels()]);
        setSettings(s);
        setModels(m);
      } catch (err) {
        setError(err instanceof Error ? err.message : "Failed to load settings.");
      }
    })();
  }, []);

  if (!settings) {
    return (
      <div className="surface-card p-6 text-sm" style={{ color: "var(--text-muted)" }}>
        {error || "Loading forensic settings…"}
      </div>
    );
  }

  const save = async () => {
    setSaving(true);
    setNotice(null);
    setError(null);
    try {
      const updated = await api.saveSettings(settings);
      setSettings(updated);
      setNotice("Settings saved and applied to future scans.");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Save failed.");
    } finally {
      setSaving(false);
    }
  };

  const reset = async () => {
    setSaving(true);
    setNotice(null);
    try {
      const updated = await api.resetSettings();
      setSettings(updated);
      setNotice("Settings reset to recommended defaults.");
    } finally {
      setSaving(false);
    }
  };

  return (
    <div className="space-y-6">
      <header className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 id="main-heading" tabIndex={-1} className="text-2xl font-bold">
            Ensemble & Pipeline Settings
          </h1>
          <p className="mt-1 text-sm" style={{ color: "var(--text-secondary)" }}>
            Configure active models, ensemble weights, decision thresholds, and video sampling depth. Changes persist in SQLite.
          </p>
        </div>
        <div className="flex gap-2">
          <button type="button" className="btn-ghost" disabled={saving} onClick={reset}>
            <RotateCcw size={14} aria-hidden="true" />
            Reset Defaults
          </button>
          <button type="button" className="btn-primary" disabled={saving} onClick={save}>
            <Save size={14} aria-hidden="true" />
            Save Settings
          </button>
        </div>
      </header>

      {notice && (
        <div
          role="status"
          className="inline-flex items-center gap-2 rounded-lg border px-4 py-2 text-sm font-medium"
          style={{
            borderColor: "var(--tone-safe)",
            background: "var(--tone-safe-soft)",
            color: "var(--tone-safe)",
          }}
        >
          <Check size={15} aria-hidden="true" />
          {notice}
        </div>
      )}
      {error && (
        <div role="alert" className="text-sm" style={{ color: "var(--tone-danger)" }}>
          {error}
        </div>
      )}

      {/* Thresholds & Sampling */}
      <section className="surface-card grid gap-5 p-5 sm:grid-cols-2">
        <div className="space-y-1.5">
          <label htmlFor="fake-th" className="text-sm font-semibold">
            Likely Manipulated Threshold: <span className="font-mono">{(settings.fake_threshold * 100).toFixed(0)}%</span>
          </label>
          <input
            id="fake-th"
            type="range"
            min={0.25}
            max={0.9}
            step={0.01}
            value={settings.fake_threshold}
            onChange={(e) => setSettings({ ...settings, fake_threshold: Number(e.target.value) })}
            className="w-full"
          />
          <p className="text-xs" style={{ color: "var(--text-muted)" }}>
            Media scoring above this probability is flagged as Likely Manipulated.
          </p>
        </div>

        <div className="space-y-1.5">
          <label htmlFor="susp-th" className="text-sm font-semibold">
            Suspicious Threshold: <span className="font-mono">{(settings.suspicious_threshold * 100).toFixed(0)}%</span>
          </label>
          <input
            id="susp-th"
            type="range"
            min={0.1}
            max={0.75}
            step={0.01}
            value={settings.suspicious_threshold}
            onChange={(e) => setSettings({ ...settings, suspicious_threshold: Number(e.target.value) })}
            className="w-full"
          />
          <p className="text-xs" style={{ color: "var(--text-muted)" }}>
            Borderline zone above Authentic and below Likely Manipulated.
          </p>
        </div>

        <div className="space-y-1.5">
          <label htmlFor="vid-fps" className="text-sm font-semibold">
            Video Sample Rate: <span className="font-mono">{settings.video_sample_fps.toFixed(1)} FPS</span>
          </label>
          <input
            id="vid-fps"
            type="range"
            min={0.2}
            max={4}
            step={0.2}
            value={settings.video_sample_fps}
            onChange={(e) => setSettings({ ...settings, video_sample_fps: Number(e.target.value) })}
            className="w-full"
          />
        </div>

        <div className="space-y-1.5">
          <label htmlFor="vid-max" className="text-sm font-semibold">
            Max Sampled Video Frames: <span className="font-mono">{settings.video_max_frames}</span>
          </label>
          <input
            id="vid-max"
            type="range"
            min={6}
            max={60}
            step={2}
            value={settings.video_max_frames}
            onChange={(e) => setSettings({ ...settings, video_max_frames: Number(e.target.value) })}
            className="w-full"
          />
        </div>

        <div className="space-y-2.5 sm:col-span-2">
          <label className="flex items-center gap-2.5 text-sm">
            <input
              type="checkbox"
              checked={settings.enable_saliency}
              onChange={(e) => setSettings({ ...settings, enable_saliency: e.target.checked })}
            />
            Generate Gradient×Input saliency explainability heatmap
          </label>
          <label className="flex items-center gap-2.5 text-sm">
            <input
              type="checkbox"
              checked={settings.analyze_faces}
              onChange={(e) => setSettings({ ...settings, analyze_faces: e.target.checked })}
            />
            Detect & independently re-score isolated face crops
          </label>
          <label className="flex items-center gap-2.5 text-sm">
            <input
              type="checkbox"
              checked={settings.analyze_video_audio}
              onChange={(e) => setSettings({ ...settings, analyze_video_audio: e.target.checked })}
            />
            Extract & analyze embedded video audio tracks with Wav2Vec2
          </label>
        </div>
      </section>

      {/* Per-Model Toggles & Weights */}
      <section className="surface-card space-y-3 p-5">
        <h2 className="text-base font-semibold">Model Ensemble Weights</h2>
        <div className="space-y-3">
          {models.map((m) => {
            const enabled = Boolean(settings.enabled_models[m.key]);
            const weight = Number(settings.model_weights[m.key] ?? m.weight);
            return (
              <div key={m.key} className="surface-subtle flex flex-col gap-3 p-3.5 sm:flex-row sm:items-center sm:justify-between">
                <div className="min-w-0">
                  <label className="flex items-center gap-2.5 font-semibold text-sm">
                    <input
                      type="checkbox"
                      checked={enabled}
                      onChange={(e) =>
                        setSettings({
                          ...settings,
                          enabled_models: { ...settings.enabled_models, [m.key]: e.target.checked },
                        })
                      }
                    />
                    <span>{m.display_name}</span>
                    <span className="badge-base badge-info">{m.modality}</span>
                  </label>
                  <p className="mt-1 pl-6 text-xs" style={{ color: "var(--text-muted)" }}>
                    {m.specialty} · {m.size_mb.toFixed(1)} MB
                  </p>
                </div>
                <div className="flex items-center gap-3 pl-6 sm:w-56 sm:pl-0">
                  <input
                    type="range"
                    min={0}
                    max={1.5}
                    step={0.05}
                    disabled={!enabled}
                    aria-label={`Weight for ${m.display_name}`}
                    value={weight}
                    onChange={(e) =>
                      setSettings({
                        ...settings,
                        model_weights: { ...settings.model_weights, [m.key]: Number(e.target.value) },
                      })
                    }
                    className="flex-1"
                  />
                  <span className="w-10 text-end font-mono text-xs font-semibold">
                    {weight.toFixed(2)}
                  </span>
                </div>
              </div>
            );
          })}
        </div>
      </section>
    </div>
  );
}
