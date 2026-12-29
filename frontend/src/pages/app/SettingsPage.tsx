import { type FormEvent, useEffect, useState } from "react";
import { api } from "../../lib/api";
import { BACKEND_DEFAULTS } from "../../lib/constants";
import { useTheme, type ThemeChoice } from "../../lib/theme";
import type { ModelInfoResponse, SettingsPayload, UserProfile } from "../../types/api";
import {
  Button,
  ErrorState,
  Input,
  Select,
  Skeleton,
  Switch,
  Tabs,
  useToast,
} from "../../components/ui";

export function SettingsPage({
  user,
  onUserUpdated,
}: {
  user: UserProfile | null;
  onUserUpdated: (next: UserProfile) => void;
}) {
  const { choice, setTheme } = useTheme();
  const { toast } = useToast();
  const [section, setSection] = useState("profile");

  // Profile
  const [fullName, setFullName] = useState(user?.full_name ?? "");
  const [savingName, setSavingName] = useState(false);

  // Security
  const [currentPassword, setCurrentPassword] = useState("");
  const [newPassword, setNewPassword] = useState("");
  const [savingPwd, setSavingPwd] = useState(false);
  const [pwdError, setPwdError] = useState<string | null>(null);

  // Pipeline settings
  const [pipeline, setPipeline] = useState<SettingsPayload | null>(null);
  const [models, setModels] = useState<ModelInfoResponse[]>([]);
  const [pipelineError, setPipelineError] = useState<string | null>(null);
  const [savingPipeline, setSavingPipeline] = useState(false);

  useEffect(() => {
    setFullName(user?.full_name ?? "");
  }, [user?.full_name]);

  useEffect(() => {
    Promise.all([api.getSettings(), api.listModels()])
      .then(([s, m]) => {
        setPipeline(s);
        setModels(m);
      })
      .catch((err) =>
        setPipelineError(err instanceof Error ? err.message : "Could not load pipeline settings.")
      );
  }, []);

  const saveProfile = async (e: FormEvent) => {
    e.preventDefault();
    if (!user || fullName.trim().length < 2) return;
    setSavingName(true);
    try {
      const updated = await api.updateProfile({ full_name: fullName.trim() });
      onUserUpdated(updated);
      toast("Profile updated.", "real");
    } catch (err) {
      toast(err instanceof Error ? err.message : "Could not update profile.", "fake");
    } finally {
      setSavingName(false);
    }
  };

  const savePassword = async (e: FormEvent) => {
    e.preventDefault();
    setPwdError(null);
    if (newPassword.length < 8) {
      setPwdError("New password must be at least 8 characters.");
      return;
    }
    setSavingPwd(true);
    try {
      await api.updateProfile({
        current_password: currentPassword,
        new_password: newPassword,
      });
      setCurrentPassword("");
      setNewPassword("");
      toast("Password updated.", "real");
    } catch (err) {
      setPwdError(err instanceof Error ? err.message : "Password change failed.");
    } finally {
      setSavingPwd(false);
    }
  };

  const savePipeline = async () => {
    if (!pipeline) return;
    setSavingPipeline(true);
    try {
      const saved = await api.saveSettings(pipeline);
      setPipeline(saved);
      toast("Pipeline settings saved.", "real");
    } catch (err) {
      toast(err instanceof Error ? err.message : "Could not save settings.", "fake");
    } finally {
      setSavingPipeline(false);
    }
  };

  const resetPipeline = async () => {
    setSavingPipeline(true);
    try {
      const saved = await api.resetSettings();
      setPipeline(saved);
      toast("Pipeline settings reset to defaults.", "real");
    } catch (err) {
      toast(err instanceof Error ? err.message : "Could not reset settings.", "fake");
    } finally {
      setSavingPipeline(false);
    }
  };

  return (
    <div className="mx-auto max-w-3xl space-y-6">
      <Tabs
        label="Settings sections"
        value={section}
        onChange={setSection}
        items={[
          { id: "profile", label: "Profile" },
          { id: "security", label: "Security" },
          { id: "appearance", label: "Appearance" },
          { id: "data", label: "Data" },
          { id: "pipeline", label: "Pipeline" },
        ]}
      />

      {section === "profile" && (
        <section className="vl-panel p-6 space-y-4">
          <h2 className="text-[16px] font-semibold">Profile</h2>
          {user ? (
            <form onSubmit={saveProfile} className="space-y-4 max-w-md">
              <Input
                label="Email"
                value={user.email}
                disabled
                hint="Email changes are not supported by the backend yet."
              />
              <Input
                label="Full name"
                value={fullName}
                onChange={(e) => setFullName(e.target.value)}
                minLength={2}
                required
              />
              <Button type="submit" variant="primary" loading={savingName}>
                Save profile
              </Button>
            </form>
          ) : (
            <p className="text-[14px] vl-muted">Sign in to edit your profile name.</p>
          )}
        </section>
      )}

      {section === "security" && (
        <section className="vl-panel p-6 space-y-5">
          <h2 className="text-[16px] font-semibold">Security</h2>
          {user ? (
            <form onSubmit={savePassword} className="space-y-4 max-w-md">
              <Input
                label="Current password"
                type="password"
                autoComplete="current-password"
                value={currentPassword}
                onChange={(e) => setCurrentPassword(e.target.value)}
                required
              />
              <Input
                label="New password"
                type="password"
                autoComplete="new-password"
                hint="At least 8 characters."
                value={newPassword}
                onChange={(e) => {
                  setNewPassword(e.target.value);
                  setPwdError(null);
                }}
                error={pwdError || undefined}
                required
              />
              <Button type="submit" variant="primary" loading={savingPwd}>
                Update password
              </Button>
            </form>
          ) : (
            <p className="text-[14px] vl-muted">Sign in to change your password.</p>
          )}
          <hr className="vl-divider" />
          <div className="space-y-1 text-[13px] vl-muted">
            <p className="font-medium" style={{ color: "var(--text)" }}>Not yet supported by backend</p>
            <p>Active session listing/revocation, password reset emails, and multi-factor authentication (MFA) have no endpoints yet.</p>
          </div>
        </section>
      )}

      {section === "appearance" && (
        <section className="vl-panel p-6 space-y-4">
          <h2 className="text-[16px] font-semibold">Appearance</h2>
          <div className="max-w-xs">
            <Select
              label="Color theme"
              value={choice}
              onChange={(e) => setTheme(e.target.value as ThemeChoice)}
              options={[
                { value: "light", label: "Light" },
                { value: "dark", label: "Dark" },
                { value: "system", label: "Match system" },
              ]}
              hint="Stored locally in this browser. Media viewers always use the dark #10151B stage."
            />
          </div>
        </section>
      )}

      {section === "data" && (
        <section className="vl-panel p-6 space-y-4">
          <h2 className="text-[16px] font-semibold">Data and retention</h2>
          <p className="text-[14px] vl-muted">{BACKEND_DEFAULTS.retentionSummary}</p>
          <p className="text-[14px] vl-muted">
            Individual analyses can be deleted from History or from each Result page.
          </p>
          <hr className="vl-divider" />
          <div className="space-y-1 text-[13px] vl-muted">
            <p className="font-medium" style={{ color: "var(--text)" }}>Not yet supported by backend</p>
            <p>Account deletion, bulk history deletion, full workspace data export, and automated artifact TTL cleanup have no endpoints yet.</p>
          </div>
        </section>
      )}

      {section === "pipeline" && (
        <section className="vl-panel p-6 space-y-5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h2 className="text-[16px] font-semibold">Analysis pipeline defaults</h2>
            <div className="flex gap-2">
              <Button variant="secondary" size="sm" disabled={savingPipeline || !pipeline} onClick={() => void resetPipeline()}>
                Reset defaults
              </Button>
              <Button variant="primary" size="sm" loading={savingPipeline} disabled={!pipeline} onClick={() => void savePipeline()}>
                Save pipeline
              </Button>
            </div>
          </div>

          {pipelineError && <ErrorState message={pipelineError} />}
          {!pipeline && !pipelineError && <Skeleton height="180px" />}

          {pipeline && (
            <div className="space-y-5">
              <div className="grid gap-4 sm:grid-cols-2">
                <Input
                  label="Likely fake threshold (0.10 – 0.95)"
                  type="number"
                  step="0.01"
                  min={0.1}
                  max={0.95}
                  value={pipeline.fake_threshold}
                  onChange={(e) =>
                    setPipeline({ ...pipeline, fake_threshold: Number(e.target.value) })
                  }
                />
                <Input
                  label="Uncertain threshold (0.05 – 0.85)"
                  type="number"
                  step="0.01"
                  min={0.05}
                  max={0.85}
                  value={pipeline.suspicious_threshold}
                  onChange={(e) =>
                    setPipeline({ ...pipeline, suspicious_threshold: Number(e.target.value) })
                  }
                />
                <Input
                  label="Video sample rate (FPS)"
                  type="number"
                  step="0.2"
                  min={0.2}
                  max={5}
                  value={pipeline.video_sample_fps}
                  onChange={(e) =>
                    setPipeline({ ...pipeline, video_sample_fps: Number(e.target.value) })
                  }
                />
                <Input
                  label="Max sampled video frames"
                  type="number"
                  min={4}
                  max={80}
                  value={pipeline.video_max_frames}
                  onChange={(e) =>
                    setPipeline({ ...pipeline, video_max_frames: Number(e.target.value) })
                  }
                />
              </div>

              <div className="space-y-2">
                <Switch
                  label="Generate saliency heatmaps"
                  checked={pipeline.enable_saliency}
                  onChange={(e) => setPipeline({ ...pipeline, enable_saliency: e.target.checked })}
                />
                <Switch
                  label="Detect and score face crops"
                  checked={pipeline.analyze_faces}
                  onChange={(e) => setPipeline({ ...pipeline, analyze_faces: e.target.checked })}
                />
                <Switch
                  label="Analyze embedded audio in videos"
                  checked={pipeline.analyze_video_audio}
                  onChange={(e) =>
                    setPipeline({ ...pipeline, analyze_video_audio: e.target.checked })
                  }
                />
              </div>

              <hr className="vl-divider" />

              <div className="space-y-3">
                <h3 className="text-[14px] font-semibold">Enabled models and weights</h3>
                {models.map((m) => {
                  const enabled = Boolean(pipeline.enabled_models[m.key]);
                  const weight = Number(pipeline.model_weights[m.key] ?? m.weight);
                  return (
                    <div
                      key={m.key}
                      className="flex flex-wrap items-center justify-between gap-3 py-2"
                      style={{ borderBlockEnd: "1px solid var(--border)" }}
                    >
                      <div className="min-w-0 flex-1">
                        <Switch
                          label={m.display_name}
                          description={`${m.modality} · ${m.license}`}
                          checked={enabled}
                          onChange={(e) =>
                            setPipeline({
                              ...pipeline,
                              enabled_models: {
                                ...pipeline.enabled_models,
                                [m.key]: e.target.checked,
                              },
                            })
                          }
                        />
                      </div>
                      <div className="w-[100px]">
                        <Input
                          aria-label={`Weight for ${m.display_name}`}
                          type="number"
                          step="0.05"
                          min={0}
                          max={2}
                          disabled={!enabled}
                          value={weight}
                          onChange={(e) =>
                            setPipeline({
                              ...pipeline,
                              model_weights: {
                                ...pipeline.model_weights,
                                [m.key]: Number(e.target.value),
                              },
                            })
                          }
                        />
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          )}
        </section>
      )}
    </div>
  );
}
