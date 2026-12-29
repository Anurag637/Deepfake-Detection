import { useState } from "react";
import { Moon, ScanSearch, Sun } from "lucide-react";
import { useTheme } from "../../lib/theme";
import type { AnalysisResponse } from "../../types/api";
import {
  Badge,
  Button,
  Checkbox,
  CopyField,
  Drawer,
  EmptyState,
  ErrorState,
  FileDropzone,
  Input,
  Modal,
  Progress,
  ScoreBar,
  Select,
  Skeleton,
  Switch,
  Table,
  Tabs,
  Tooltip,
  useToast,
} from "../../components/ui";
import { VerdictPanel } from "../../components/forensics/VerdictPanel";

const SAMPLE_PANEL_DATA: AnalysisResponse = {
  id: "styleguide-sample",
  created_at: new Date().toISOString(),
  filename: "example.jpg",
  media_type: "image",
  mime_type: "image/jpeg",
  file_size_bytes: 120000,
  sha256_hash: "a".repeat(64),
  width: 512,
  height: 512,
  duration_sec: null,
  verdict: "Inconclusive",
  risk_level: "moderate",
  fake_probability: 0.42,
  authenticity_score: 58,
  confidence: 0.52,
  agreement_score: 0.4,
  processing_ms: 412,
  summary: "Styleguide preview only.",
  is_starred: false,
  notes: "",
  neural_score: 0.42,
  face_score: null,
  audio_score: null,
  forensic_heuristic_score: 0.12,
  fusion_breakdown: {},
  model_scores: [
    {
      model_key: "cf_vit",
      hf_id: "example",
      display_name: "Model A",
      short_name: "Model A",
      architecture: "ViT",
      modality: "image",
      weight: 0.5,
      fake_probability: 0.18,
      real_probability: 0.82,
      predicted_label: "Real",
      latency_ms: 120,
      device: "cpu",
      raw_labels: {},
      error: null,
    },
    {
      model_key: "swin",
      hf_id: "example",
      display_name: "Model B",
      short_name: "Model B",
      architecture: "Swin",
      modality: "image",
      weight: 0.5,
      fake_probability: 0.78,
      real_probability: 0.22,
      predicted_label: "Fake",
      latency_ms: 180,
      device: "cpu",
      raw_labels: {},
      error: null,
    },
    {
      model_key: "err_model",
      hf_id: "example",
      display_name: "Model C",
      short_name: "Model C",
      architecture: "ViT",
      modality: "image",
      weight: 0,
      fake_probability: 0,
      real_probability: 0,
      predicted_label: "Error",
      latency_ms: 0,
      device: "cpu",
      raw_labels: {},
      error: "Weights unavailable offline",
    },
  ],
  audio_model_scores: [],
  faces: [],
  image_forensics: null,
  audio_forensics: null,
  temporal: null,
  metadata: null,
  findings: [
    {
      severity: "medium",
      title: "Model disagreement",
      detail: "Model A and Model B disagree by 60 percentage points.",
      source: "Styleguide",
    },
  ],
  artifacts: {},
  thumbnail_url: null,
  saliency_method: null,
};

export function StyleguidePage() {
  const { resolved, toggleTheme } = useTheme();
  const { toast } = useToast();
  const [tab, setTab] = useState("one");
  const [checked, setChecked] = useState(true);
  const [sw, setSw] = useState(false);
  const [modalOpen, setModalOpen] = useState(false);
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [files, setFiles] = useState<File[]>([]);

  return (
    <div className="mx-auto max-w-5xl space-y-10 px-6 py-10">
      <header className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="vl-page-title">Component styleguide (dev only)</h1>
          <p className="text-[14px] vl-muted">
            Current theme: <strong>{resolved}</strong>. Toggle to inspect all tokens and states in both themes.
          </p>
        </div>
        <Button variant="secondary" onClick={toggleTheme}>
          {resolved === "dark" ? <Sun size={15} aria-hidden="true" /> : <Moon size={15} aria-hidden="true" />}
          Switch to {resolved === "dark" ? "light" : "dark"}
        </Button>
      </header>

      <section className="vl-panel p-6 space-y-4">
        <h2 className="vl-section-title">Buttons</h2>
        <div className="flex flex-wrap gap-3">
          <Button variant="primary">Primary</Button>
          <Button variant="secondary">Secondary</Button>
          <Button variant="quiet">Quiet</Button>
          <Button variant="danger">Danger</Button>
          <Button variant="primary" loading>Loading</Button>
          <Button variant="secondary" disabled>Disabled</Button>
        </div>
      </section>

      <section className="vl-panel p-6 grid gap-4 sm:grid-cols-2">
        <Input label="Text input" placeholder="Enter value" hint="Helper text" />
        <Input label="Input with error" defaultValue="bad-email" error="Enter a valid email address." />
        <Select
          label="Select"
          options={[
            { value: "image", label: "Image" },
            { value: "video", label: "Video" },
            { value: "audio", label: "Audio" },
          ]}
        />
        <div className="space-y-2 pt-4">
          <Checkbox
            label="Checkbox control"
            checked={checked}
            onChange={(e) => setChecked(e.target.checked)}
          />
          <Switch
            label="Switch control"
            checked={sw}
            onChange={(e) => setSw(e.target.checked)}
          />
        </div>
      </section>

      <section className="vl-panel p-6 space-y-4">
        <h2 className="vl-section-title">Tabs, badges, tooltip, copy</h2>
        <Tabs
          label="Sample tabs"
          value={tab}
          onChange={setTab}
          items={[
            { id: "one", label: "Overview" },
            { id: "two", label: "Metadata" },
            { id: "three", label: "Disabled", disabled: true },
          ]}
        />
        <div className="flex flex-wrap items-center gap-2">
          <Badge tone="neutral">Neutral</Badge>
          <Badge tone="accent">Accent</Badge>
          <Badge tone="fake">Likely fake</Badge>
          <Badge tone="real">Likely real</Badge>
          <Badge tone="uncertain">Uncertain</Badge>
          <Tooltip content="Toggletips stay dismissible with Escape and hoverable under WCAG 1.4.13." />
        </div>
        <CopyField label="SHA-256" value="e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855" />
      </section>

      <section className="vl-panel p-6 space-y-4">
        <h2 className="vl-section-title">Overlays and notifications</h2>
        <div className="flex flex-wrap gap-2">
          <Button variant="secondary" onClick={() => setModalOpen(true)}>Open modal</Button>
          <Button variant="secondary" onClick={() => setDrawerOpen(true)}>Open drawer</Button>
          <Button variant="secondary" onClick={() => toast("Saved changes.", "real")}>Success toast</Button>
          <Button variant="secondary" onClick={() => toast("Something failed.", "fake")}>Error toast</Button>
        </div>
      </section>

      <section className="vl-panel p-6 space-y-4">
        <h2 className="vl-section-title">Progress, skeletons, and score bars</h2>
        <Progress label="Upload progress" value={64} max={100} showValue />
        <Progress label="Indeterminate job" />
        <div className="space-y-2">
          <Skeleton height="20px" width="220px" />
          <Skeleton height="14px" />
        </div>
        <div className="space-y-3 max-w-md">
          <ScoreBar label="Model A" value={18} tone="real" />
          <ScoreBar label="Model B" value={48} tone="uncertain" />
          <ScoreBar label="Model C" value={84} tone="fake" />
        </div>
      </section>

      <Table
        caption="Sample table"
        rows={[
          { id: "1", name: "photo.jpg", type: "Image", score: "12.4%" },
          { id: "2", name: "clip.mp4", type: "Video", score: "74.0%" },
        ]}
        rowKey={(r) => r.id}
        columns={[
          { id: "name", header: "File", isRowHeader: true, sortable: true, render: (r) => r.name },
          { id: "type", header: "Type", render: (r) => r.type },
          { id: "score", header: "Risk", sortable: true, render: (r) => <span className="vl-tabular">{r.score}</span> },
        ]}
      />

      <div className="grid gap-6 md:grid-cols-2 items-start">
        <div className="space-y-4">
          <FileDropzone
            accept="image/*"
            label="Drop a file here"
            hint="PNG or JPG up to 25 MB"
            files={files}
            onFilesSelected={setFiles}
            onClear={() => setFiles([])}
          />
          <ErrorState message="Example API failure banner with retry." onRetry={() => toast("Retried.")} />
          <div className="vl-panel">
            <EmptyState
              icon={<ScanSearch size={24} />}
              title="No items yet"
              description="Empty states replace hard-coded demo rows."
            />
          </div>
        </div>
        <VerdictPanel analysis={SAMPLE_PANEL_DATA} isSample />
      </div>

      <Modal
        open={modalOpen}
        title="Example modal"
        description="Closes with Escape, close button, or outside click."
        onClose={() => setModalOpen(false)}
        footer={<Button variant="primary" onClick={() => setModalOpen(false)}>Close</Button>}
      />
      <Drawer open={drawerOpen} title="Example drawer" onClose={() => setDrawerOpen(false)}>
        <p className="p-4 text-[14px] vl-muted">Drawer body content.</p>
      </Drawer>
    </div>
  );
}
