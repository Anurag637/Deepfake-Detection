import { useState } from "react";
import {
  ArrowRight,
  AudioLines,
  Building2,
  Camera,
  Check,
  ChevronDown,
  Code2,
  Copy,
  Cpu,
  ExternalLink,
  FileText,
  Film,
  GraduationCap,
  KeyRound,
  Layers,
  Lock,
  Moon,
  Newspaper,
  ScanFace,
  ShieldCheck,
  Sparkles,
  Sun,
  UserCheck,
} from "lucide-react";
import type { HealthResponse, UserProfile } from "../types/api";

interface LandingPageProps {
  user: UserProfile | null;
  health: HealthResponse | null;
  theme: "dark" | "light" | "system";
  onToggleTheme: () => void;
  onLaunchApp: (route?: string) => void;
  onNavigateAuth: (mode: "login" | "signup") => void;
}

const SNIPPETS = {
  curl: `curl -X POST http://127.0.0.1:8000/api/v1/analyze/image \\
  -H "Authorization: Bearer vl_live_your_api_key" \\
  -F "file=@suspect_portrait.jpg"`,
  python: `import requests

resp = requests.post(
    "http://127.0.0.1:8000/api/v1/analyze/image",
    headers={"Authorization": "Bearer vl_live_your_api_key"},
    files={"file": open("suspect_portrait.jpg", "rb")},
)
data = resp.json()
print(data["verdict"], data["authenticity_score"], data["sha256_hash"])`,
  js: `const form = new FormData();
form.append("file", fileInput.files[0]);

const res = await fetch("http://127.0.0.1:8000/api/v1/analyze/image", {
  method: "POST",
  headers: { Authorization: "Bearer vl_live_your_api_key" },
  body: form,
});
const report = await res.json();
console.log(report.verdict, report.fake_probability);`,
};

const MODEL_STACK = [
  {
    name: "CommunityForensics ViT-Small",
    modality: "Image / Video",
    arch: "ViT-S (384px, sigmoid)",
    specialty: "CVPR 2025 · 4,803 GAN & diffusion generators",
    license: "MIT",
  },
  {
    name: "SigLIP-512 Deepfake Detector v1",
    modality: "Image / Video",
    arch: "SigLIP-Base-Patch16-512",
    specialty: "High-res semantic & synthetic media cues",
    license: "Apache-2.0",
  },
  {
    name: "ViT Deepfake Detector v2",
    modality: "Image / Video",
    arch: "ViT-Base-Patch16-224",
    specialty: "Portrait lighting, skin & blending artifacts",
    license: "Apache-2.0",
  },
  {
    name: "Swin SDXL / AI-Art Detector",
    modality: "Image / Video",
    arch: "Swin Transformer",
    specialty: "Diffusion & SDXL generation detection",
    license: "CC-BY-NC-3.0",
  },
  {
    name: "Wav2Vec2 Audio Deepfake v2",
    modality: "Audio / Track",
    arch: "Wav2Vec2 (16 kHz raw)",
    specialty: "TTS, voice cloning & neural vocoder artifacts",
    license: "Apache-2.0",
  },
];

const FAQS = [
  {
    q: "Does my uploaded media leave my machine?",
    a: "No. VeriLens AI runs inference locally on your own GPU or CPU using open-weight Hugging Face models cached on disk. Nothing is uploaded to third-party APIs.",
  },
  {
    q: "Are the pricing tiers real payment subscriptions?",
    a: "This repository is open-source (MIT) and self-hostable. The Starter, Pro Studio, and Enterprise tiers let you experience real quota enforcement, API keys, and SaaS billing UX inside your local sandbox without collecting credit cards.",
  },
  {
    q: "Can VeriLens detect audio deepfakes and video face-swaps together?",
    a: "Yes. Videos are decoded via PyAV (no external FFmpeg binary required), sampled into keyframes with face-crop re-scoring and temporal flicker metrics, and the embedded audio stream is independently evaluated by Wav2Vec2.",
  },
  {
    q: "How accurate is deepfake detection in the wild?",
    a: "No detector is 100% infallible. Heavy social-media compression, low lighting, or unseen generative models can reduce confidence. VeriLens reports ensemble agreement and flags borderline inputs as Inconclusive rather than overstating certainty.",
  },
];

export function LandingPage({
  user,
  health,
  theme,
  onToggleTheme,
  onLaunchApp,
  onNavigateAuth,
}: LandingPageProps) {
  const [lang, setLang] = useState<"curl" | "python" | "js">("curl");
  const [copiedCode, setCopiedCode] = useState(false);

  const copySnippet = async () => {
    try {
      await navigator.clipboard.writeText(SNIPPETS[lang]);
      setCopiedCode(true);
      setTimeout(() => setCopiedCode(false), 1800);
    } catch {
      // Clipboard blocked in non-HTTPS context
    }
  };

  return (
    <div className="min-h-dvh">
      {/* Sticky SaaS Navbar */}
      <header
        className="sticky top-0 z-30 border-b backdrop-blur-md"
        style={{
          background: "color-mix(in oklab, var(--bg-surface) 88%, transparent)",
          borderColor: "var(--border-subtle)",
        }}
      >
        <div className="mx-auto flex max-w-7xl items-center justify-between gap-4 px-4 py-3.5 sm:px-6">
          <a href="#top" className="flex items-center gap-2.5 no-underline" style={{ color: "var(--text-primary)" }}>
            <span
              className="flex h-9 w-9 items-center justify-center rounded-xl"
              style={{ background: "var(--accent)", color: "var(--accent-contrast)" }}
              aria-hidden="true"
            >
              <ShieldCheck size={20} />
            </span>
            <span className="text-base font-bold" style={{ fontFamily: "var(--font-display)" }}>
              VeriLens <span style={{ color: "var(--accent)" }}>AI</span>
            </span>
          </a>

          <nav aria-label="Marketing" className="hidden items-center gap-6 text-sm font-medium md:flex">
            <a href="#features" style={{ color: "var(--text-secondary)" }}>Features</a>
            <a href="#pipeline" style={{ color: "var(--text-secondary)" }}>Pipeline</a>
            <a href="#models" style={{ color: "var(--text-secondary)" }}>Models</a>
            <a href="#pricing" style={{ color: "var(--text-secondary)" }}>Plans</a>
            <a href="#api" style={{ color: "var(--text-secondary)" }}>API</a>
            <a href="#faq" style={{ color: "var(--text-secondary)" }}>FAQ</a>
          </nav>

          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={onToggleTheme}
              className="btn-ghost p-2"
              aria-label="Toggle color theme"
            >
              {theme === "dark" ? <Sun size={16} aria-hidden="true" /> : <Moon size={16} aria-hidden="true" />}
            </button>
            {user ? (
              <button type="button" className="btn-primary" onClick={() => onLaunchApp("overview")}>
                Open Studio <ArrowRight size={15} aria-hidden="true" />
              </button>
            ) : (
              <>
                <button type="button" className="btn-ghost hidden sm:inline-flex" onClick={() => onNavigateAuth("login")}>
                  Sign in
                </button>
                <button type="button" className="btn-primary" onClick={() => onNavigateAuth("signup")}>
                  Start Free <ArrowRight size={15} aria-hidden="true" />
                </button>
              </>
            )}
          </div>
        </div>
      </header>

      <main id="top">
        {/* Hero Section */}
        <section className="forensic-grid-bg border-b" style={{ borderColor: "var(--border-subtle)" }}>
          <div className="mx-auto grid max-w-7xl items-center gap-10 px-4 py-16 sm:px-6 lg:grid-cols-[1.15fr_1fr] lg:py-24">
            <div className="space-y-6">
              <div className="inline-flex items-center gap-2 rounded-full border px-3 py-1 text-xs font-semibold"
                style={{
                  borderColor: "var(--accent)",
                  background: "var(--accent-soft)",
                  color: "var(--accent)",
                }}
              >
                <Sparkles size={13} aria-hidden="true" />
                <span>v2.0 · Multimodal Deepfake Forensics SaaS</span>
              </div>

              <h1 className="text-4xl font-bold leading-[1.08] tracking-tight sm:text-5xl lg:text-[3.35rem]">
                Detect Deepfakes &amp; Synthetic Media{" "}
                <span style={{ color: "var(--accent)" }}>With Forensic Proof.</span>
              </h1>

              <p className="max-w-xl text-base leading-relaxed sm:text-lg" style={{ color: "var(--text-secondary)" }}>
                A local-first SaaS forensics platform combining a 4-model vision ensemble (CVPR 2025), Wav2Vec2 voice spoof detection, saliency heatmaps, ELA/FFT signal maps, REST API keys, and signed PDF dossiers.
              </p>

              <div className="flex flex-wrap gap-3">
                <button
                  type="button"
                  className="btn-primary px-5 py-3 text-sm"
                  onClick={() => (user ? onLaunchApp("analyze") : onNavigateAuth("signup"))}
                >
                  Launch Forensics Studio <ArrowRight size={16} aria-hidden="true" />
                </button>
                <button
                  type="button"
                  className="btn-ghost px-5 py-3 text-sm"
                  onClick={() => onLaunchApp("analyze")}
                >
                  Try Instant Scan
                </button>
              </div>

              <div className="flex flex-wrap items-center gap-x-5 gap-y-2 pt-2 text-xs" style={{ color: "var(--text-muted)" }}>
                <span className="inline-flex items-center gap-1.5">
                  <Lock size={13} aria-hidden="true" />
                  100% Local GPU Privacy
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <Cpu size={13} aria-hidden="true" />
                  {health?.gpu_name ? `${health.gpu_name} Ready` : "CUDA / CPU Auto-Detect"}
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <FileText size={13} aria-hidden="true" />
                  SHA-256 + PDF Exports
                </span>
              </div>
            </div>

            {/* Architectural Console Preview Card */}
            <div className="surface-card overflow-hidden p-5 sm:p-6">
              <div className="flex items-center justify-between border-b pb-3" style={{ borderColor: "var(--border-subtle)" }}>
                <div className="flex items-center gap-2">
                  <span className="h-2.5 w-2.5 rounded-full" style={{ background: "#ef4444" }} aria-hidden="true" />
                  <span className="h-2.5 w-2.5 rounded-full" style={{ background: "#f59e0b" }} aria-hidden="true" />
                  <span className="h-2.5 w-2.5 rounded-full" style={{ background: "#10b981" }} aria-hidden="true" />
                  <span className="ml-2 font-mono text-xs" style={{ color: "var(--text-muted)" }}>
                    verilens.studio / analysis-pipeline
                  </span>
                </div>
                <span className="badge-base badge-info">Architecture Preview</span>
              </div>

              <div className="mt-5 space-y-3">
                {[
                  { icon: Layers, label: "1. Vision Ensemble", detail: "CF-ViT · SigLIP-512 · ViT-v2 · Swin-SDXL", tag: "4 Models" },
                  { icon: ScanFace, label: "2. Face-Crop Isolation", detail: "Padded Haar Ensemble + Per-Face Scoring", tag: "Localized" },
                  { icon: AudioLines, label: "3. Audio Track Check", detail: "PyAV 16 kHz Extract → Wav2Vec2-v2", tag: "Voice Spoof" },
                  { icon: Sparkles, label: "4. Signal Forensics", detail: "Gradient×Input · ELA · 2D FFT · Noise · C2PA", tag: "Explainable" },
                  { icon: FileText, label: "5. Verdict & Export", detail: "Consensus Score + SHA-256 + ReportLab PDF", tag: "Audit-Ready" },
                ].map((stage) => {
                  const Icon = stage.icon;
                  return (
                    <div key={stage.label} className="surface-subtle flex items-center gap-3.5 p-3">
                      <span
                        className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg"
                        style={{ background: "var(--accent-soft)", color: "var(--accent)" }}
                        aria-hidden="true"
                      >
                        <Icon size={17} />
                      </span>
                      <div className="min-w-0 flex-1">
                        <p className="text-xs font-semibold">{stage.label}</p>
                        <p className="truncate font-mono text-[11px]" style={{ color: "var(--text-muted)" }}>
                          {stage.detail}
                        </p>
                      </div>
                      <span className="shrink-0 font-mono text-[10px] font-semibold" style={{ color: "var(--accent)" }}>
                        {stage.tag}
                      </span>
                    </div>
                  );
                })}
              </div>
            </div>
          </div>
        </section>

        {/* Built For / Enterprise Use Cases Strip */}
        <section className="border-b py-12" style={{ borderColor: "var(--border-subtle)", background: "var(--bg-surface)" }} aria-label="Enterprise use cases">
          <div className="mx-auto max-w-7xl px-4 sm:px-6">
            <p className="text-center text-xs font-semibold uppercase tracking-widest" style={{ color: "var(--text-muted)" }}>
              Designed for real-world media verification teams
            </p>
            <div className="mt-6 grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
              {[
                { icon: Newspaper, title: "Newsrooms & Fact-Checkers", desc: "Verify viral images, clips, and voice notes before publication." },
                { icon: Building2, title: "Trust & Safety Teams", desc: "Integrate /api/v1/* scoring into automated moderation queues." },
                { icon: UserCheck, title: "KYC & Identity Fraud", desc: "Catch face swaps, liveness spoofs, and cloned voice calls." },
                { icon: GraduationCap, title: "Research & Academia", desc: "Transparent open weights plus reproducible PyTorch training CLI." },
              ].map((uc) => {
                const Icon = uc.icon;
                return (
                  <div key={uc.title} className="surface-subtle flex items-start gap-3 p-4">
                    <span className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg" style={{ background: "var(--accent-soft)", color: "var(--accent)" }} aria-hidden="true">
                      <Icon size={17} />
                    </span>
                    <div>
                      <h3 className="text-sm font-semibold">{uc.title}</h3>
                      <p className="mt-0.5 text-xs leading-relaxed" style={{ color: "var(--text-muted)" }}>{uc.desc}</p>
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        </section>

        {/* Capabilities Bento Grid */}
        <section id="features" className="mx-auto max-w-7xl px-4 py-16 sm:px-6">
          <div className="max-w-2xl">
            <p className="text-xs font-semibold uppercase tracking-wider" style={{ color: "var(--accent)" }}>
              Platform Capabilities
            </p>
            <h2 className="mt-1.5 text-3xl font-bold">Everything a Modern Trust &amp; Safety Team Needs</h2>
            <p className="mt-2 text-sm leading-relaxed" style={{ color: "var(--text-secondary)" }}>
              Built to replace fragile single-model demos with a transparent, multi-signal digital forensics workbench and REST API.
            </p>
          </div>

          <div className="mt-8 grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
            {[
              {
                icon: Layers,
                title: "Multi-Architecture Ensemble",
                body: "Fuses CVPR 2025 CommunityForensics ViT, SigLIP-512, ViT-v2, and Swin-SDXL with disagreement detection to surface uncertainty honestly.",
              },
              {
                icon: Film,
                title: "Video Temporal + Audio",
                body: "Adaptive keyframe sampling, per-frame risk curve, flicker index, and embedded voice track deepfake detection via PyAV + Wav2Vec2.",
              },
              {
                icon: Sparkles,
                title: "Explainability & Signal Maps",
                body: "Interactive before/after slider comparing Original against Gradient×Input saliency heatmaps, JPEG ELA, 2D FFT spectrum, and sensor noise.",
              },
              {
                icon: Camera,
                title: "Live Webcam Monitor",
                body: "Real-time browser camera stream scoring with configurable intervals, rolling risk sparkline, and one-click snapshot archiving.",
              },
              {
                icon: KeyRound,
                title: "Developer REST API & Keys",
                body: "Issue scoped vl_live_ API keys, authenticate /api/v1/* endpoints, enforce monthly workspace quotas, and inspect live usage analytics.",
              },
              {
                icon: FileText,
                title: "Case Archive & PDF Dossiers",
                body: "Persistent SQLite evidence vault with search, filters, starring, analyst notes, SHA-256 chain-of-custody digests, and ReportLab PDF export.",
              },
            ].map((item) => {
              const Icon = item.icon;
              return (
                <article key={item.title} className="surface-card p-5">
                  <span
                    className="flex h-10 w-10 items-center justify-center rounded-xl"
                    style={{ background: "var(--accent-soft)", color: "var(--accent)" }}
                    aria-hidden="true"
                  >
                    <Icon size={19} />
                  </span>
                  <h3 className="mt-4 text-base font-semibold">{item.title}</h3>
                  <p className="mt-1.5 text-sm leading-relaxed" style={{ color: "var(--text-secondary)" }}>
                    {item.body}
                  </p>
                </article>
              );
            })}
          </div>
        </section>

        {/* Pipeline Steps */}
        <section id="pipeline" className="border-y py-16" style={{ borderColor: "var(--border-subtle)", background: "var(--bg-surface)" }}>
          <div className="mx-auto max-w-7xl px-4 sm:px-6">
            <h2 className="text-center text-3xl font-bold">From Raw Upload to Audit-Ready Verdict</h2>
            <div className="mt-10 grid gap-5 md:grid-cols-4">
              {[
                { step: "01", title: "Ingest & Hash", desc: "Upload image, video, audio, or call /api/v1/*. SHA-256 digest is recorded immediately." },
                { step: "02", title: "Neural Inference", desc: "GPU fp16 ensemble scores full frames, isolated face crops, and 16 kHz audio segments." },
                { step: "03", title: "Forensic Maps", desc: "Computes ELA, 2D FFT periodic peak checks, residual noise, metadata markers, and saliency." },
                { step: "04", title: "Report & Archive", desc: "Weighted consensus verdict, case history record, and downloadable PDF/JSON report." },
              ].map((s) => (
                <div key={s.step} className="surface-subtle p-5">
                  <span className="font-mono text-2xl font-bold" style={{ color: "var(--accent)" }}>
                    {s.step}
                  </span>
                  <h3 className="mt-2 text-base font-semibold">{s.title}</h3>
                  <p className="mt-1.5 text-xs leading-relaxed" style={{ color: "var(--text-secondary)" }}>
                    {s.desc}
                  </p>
                </div>
              ))}
            </div>
          </div>
        </section>

        {/* Transparent Model Stack */}
        <section id="models" className="mx-auto max-w-7xl px-4 py-16 sm:px-6">
          <div className="max-w-2xl">
            <p className="text-xs font-semibold uppercase tracking-wider" style={{ color: "var(--accent)" }}>
              Open-Weight Transparency
            </p>
            <h2 className="mt-1.5 text-3xl font-bold">Verified Pretrained Model Stack</h2>
            <p className="mt-2 text-sm" style={{ color: "var(--text-secondary)" }}>
              No invented accuracy badges — every model below is publicly auditable on Hugging Face, with custom training/evaluation scripts included in <code>src/</code>.
            </p>
          </div>
          <div className="surface-card vl-table-wrapper mt-6" tabIndex={0} role="region" aria-label="Pretrained models">
            <table className="vl-table">
              <caption className="visually-hidden">Active pretrained models and licenses</caption>
              <thead>
                <tr>
                  <th scope="col">Model</th>
                  <th scope="col">Modality</th>
                  <th scope="col">Architecture</th>
                  <th scope="col">Specialty</th>
                  <th scope="col">License</th>
                </tr>
              </thead>
              <tbody>
                {MODEL_STACK.map((m) => (
                  <tr key={m.name}>
                    <th scope="row" className="font-semibold">{m.name}</th>
                    <td data-label="Modality" className="font-mono text-xs">{m.modality}</td>
                    <td data-label="Architecture" className="font-mono text-xs">{m.arch}</td>
                    <td data-label="Specialty" className="text-xs" style={{ color: "var(--text-secondary)" }}>{m.specialty}</td>
                    <td data-label="License"><span className="badge-base badge-info">{m.license}</span></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>

        {/* Sandbox SaaS Pricing Tiers */}
        <section id="pricing" className="border-y py-16" style={{ borderColor: "var(--border-subtle)", background: "var(--bg-surface)" }}>
          <div className="mx-auto max-w-7xl px-4 sm:px-6">
            <div className="mx-auto max-w-2xl text-center">
              <p className="text-xs font-semibold uppercase tracking-wider" style={{ color: "var(--accent)" }}>
                Self-Hosted &amp; Sandbox Tiers
              </p>
              <h2 className="mt-1.5 text-3xl font-bold">Simple Workspace Plans</h2>
              <p className="mt-2 text-sm" style={{ color: "var(--text-secondary)" }}>
                Switch between plans freely inside your workspace to test real monthly quota enforcement and API access (no credit card required).
              </p>
            </div>

            <div className="mt-10 grid gap-5 lg:grid-cols-3">
              {[
                {
                  name: "Starter",
                  price: "$0",
                  period: "/ month · local sandbox",
                  desc: "Ideal for students, researchers, and solo journalists.",
                  features: [
                    "50 forensic scans / month",
                    "Image, Video & Audio ensemble",
                    "ELA, FFT, Noise & Saliency maps",
                    "PDF & JSON dossier exports",
                  ],
                  highlight: false,
                  cta: "Start Free",
                },
                {
                  name: "Pro Studio",
                  price: "$29",
                  period: "/ month · sandbox preview",
                  desc: "For analysts, creators, and automated moderation apps.",
                  features: [
                    "1,000 forensic scans / month",
                    "Scoped vl_live_ API keys",
                    "Batch scanning (up to 12 files)",
                    "Live analytics & case notes vault",
                  ],
                  highlight: true,
                  cta: "Try Pro Sandbox",
                },
                {
                  name: "Enterprise",
                  price: "Custom",
                  period: "dedicated GPU / on-prem",
                  desc: "High-volume trust & safety pipelines with air-gapped deploys.",
                  features: [
                    "25,000+ scans / month quota",
                    "Air-gapped Docker & CUDA hosting",
                    "Custom timm backbone fine-tuning",
                    "Full audit trail & SHA-256 exports",
                  ],
                  highlight: false,
                  cta: "Explore Enterprise",
                },
              ].map((tier) => (
                <div
                  key={tier.name}
                  className="surface-card flex flex-col justify-between p-6"
                  style={tier.highlight ? { borderColor: "var(--accent)", borderWidth: "2px" } : undefined}
                >
                  <div>
                    <div className="flex items-center justify-between gap-2">
                      <h3 className="text-lg font-bold">{tier.name}</h3>
                      {tier.highlight && <span className="badge-base badge-info">Popular</span>}
                    </div>
                    <div className="mt-4 flex items-baseline gap-1.5">
                      <span className="text-4xl font-bold" style={{ fontFamily: "var(--font-display)" }}>
                        {tier.price}
                      </span>
                      <span className="text-xs" style={{ color: "var(--text-muted)" }}>
                        {tier.period}
                      </span>
                    </div>
                    <p className="mt-2 text-xs" style={{ color: "var(--text-secondary)" }}>
                      {tier.desc}
                    </p>
                    <ul className="mt-5 space-y-2.5 text-sm">
                      {tier.features.map((f) => (
                        <li key={f} className="flex items-start gap-2">
                          <Check size={16} className="mt-0.5 shrink-0" style={{ color: "var(--tone-safe)" }} aria-hidden="true" />
                          <span>{f}</span>
                        </li>
                      ))}
                    </ul>
                  </div>
                  <button
                    type="button"
                    className={`${tier.highlight ? "btn-primary" : "btn-ghost"} mt-7 w-full justify-center py-2.5`}
                    onClick={() => (user ? onLaunchApp("billing") : onNavigateAuth("signup"))}
                  >
                    {tier.cta}
                  </button>
                </div>
              ))}
            </div>
          </div>
        </section>

        {/* Developer API Snippet */}
        <section id="api" className="mx-auto max-w-7xl px-4 py-16 sm:px-6">
          <div className="grid items-center gap-8 lg:grid-cols-[1fr_1.15fr]">
            <div className="space-y-4">
              <p className="inline-flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider" style={{ color: "var(--accent)" }}>
                <Code2 size={14} aria-hidden="true" />
                Developer-First API
              </p>
              <h2 className="text-3xl font-bold">Integrate Deepfake Verification in 3 Lines</h2>
              <p className="text-sm leading-relaxed" style={{ color: "var(--text-secondary)" }}>
                Generate scoped <code>vl_live_</code> keys inside the Developer Console and submit images, videos, or voice clips over REST. Interactive OpenAPI documentation is served live at <code>/docs</code>.
              </p>
              <div className="flex flex-wrap gap-2.5">
                <button type="button" className="btn-primary" onClick={() => (user ? onLaunchApp("developers") : onNavigateAuth("signup"))}>
                  Create API Key
                </button>
                <a href="/docs" target="_blank" rel="noreferrer" className="btn-ghost">
                  Swagger /docs <ExternalLink size={14} aria-hidden="true" />
                </a>
              </div>
            </div>

            <div className="surface-card overflow-hidden">
              <div className="flex items-center justify-between gap-2 border-b px-3 py-2" style={{ borderColor: "var(--border-subtle)" }}>
                <div className="flex items-center gap-1">
                  {(["curl", "python", "js"] as const).map((k) => (
                    <button
                      key={k}
                      type="button"
                      aria-pressed={lang === k}
                      onClick={() => setLang(k)}
                      className={lang === k ? "btn-primary py-1 px-3 text-xs" : "btn-ghost py-1 px-3 text-xs"}
                    >
                      {k === "curl" ? "cURL" : k === "python" ? "Python" : "JavaScript"}
                    </button>
                  ))}
                </div>
                <button type="button" onClick={copySnippet} className="btn-ghost py-1 px-2.5 text-xs">
                  {copiedCode ? <Check size={13} aria-hidden="true" /> : <Copy size={13} aria-hidden="true" />}
                  {copiedCode ? "Copied" : "Copy"}
                </button>
              </div>
              <pre
                className="overflow-x-auto p-4 font-mono text-xs leading-relaxed"
                style={{ background: "#060b14", color: "#e2e8f0", margin: 0 }}
              >
                <code>{SNIPPETS[lang]}</code>
              </pre>
            </div>
          </div>
        </section>

        {/* FAQ */}
        <section id="faq" className="mx-auto max-w-3xl px-4 pb-20 sm:px-6">
          <h2 className="text-center text-3xl font-bold">Frequently Asked Questions</h2>
          <div className="mt-8 space-y-3">
            {FAQS.map((item) => (
              <details key={item.q} className="surface-card group p-4">
                <summary className="flex cursor-pointer list-none items-center justify-between gap-3 text-sm font-semibold">
                  <span>{item.q}</span>
                  <ChevronDown size={16} className="shrink-0 transition-transform group-open:rotate-180" aria-hidden="true" />
                </summary>
                <p className="mt-2.5 text-sm leading-relaxed" style={{ color: "var(--text-secondary)" }}>
                  {item.a}
                </p>
              </details>
            ))}
          </div>
        </section>
      </main>

      {/* Footer */}
      <footer className="border-t py-10" style={{ borderColor: "var(--border-subtle)", background: "var(--bg-surface)" }}>
        <div className="mx-auto flex max-w-7xl flex-col items-start justify-between gap-6 px-4 sm:flex-row sm:items-center sm:px-6">
          <div>
            <p className="text-sm font-bold" style={{ fontFamily: "var(--font-display)" }}>
              VeriLens AI — Multimodal Deepfake Forensics Platform
            </p>
            <p className="mt-1 text-xs" style={{ color: "var(--text-muted)" }}>
              Built by Anurag Pandey (@Anurag637) · MIT License · Probabilistic analysis is not standalone legal proof.
            </p>
          </div>
          <div className="flex flex-wrap gap-4 text-xs font-medium">
            <a href="https://github.com/Anurag637/Deepfake-Detection" target="_blank" rel="noreferrer" style={{ color: "var(--accent)" }}>
              GitHub
            </a>
            <a href="/docs" target="_blank" rel="noreferrer" style={{ color: "var(--text-secondary)" }}>
              OpenAPI Docs
            </a>
            <button type="button" onClick={() => onLaunchApp("analyze")} style={{ color: "var(--text-secondary)", background: "none", border: 0, cursor: "pointer", padding: 0 }}>
              Launch Studio
            </button>
          </div>
        </div>
      </footer>
    </div>
  );
}
