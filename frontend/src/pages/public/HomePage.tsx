import { useEffect, useState } from "react";
import { ChevronDown } from "lucide-react";
import type { AnalysisResponse } from "../../types/api";
import { BACKEND_DEFAULTS, ESTIMATE_DISCLAIMER, METADATA_DISCLAIMER } from "../../lib/constants";
import { Link } from "../../lib/router";
import { Badge, Skeleton, Tabs } from "../../components/ui";
import { BeforeAfterSlider } from "../../components/forensics/BeforeAfterSlider";
import { CodeTabs } from "../../components/forensics/CodeTabs";
import { VerdictPanel } from "../../components/forensics/VerdictPanel";

const EVIDENCE_CHECKS = [
  {
    name: "Vision ensemble (4 default models)",
    canTell: "Spots statistical artifacts left by GANs, diffusion models, and face-swap generators across full images and isolated faces.",
    cannotTell: "Cannot prove intent or origin. Heavily compressed screenshots and unseen generators can produce false negatives or disagreements.",
  },
  {
    name: "Audio ensemble (3 default models)",
    canTell: "Evaluates 4-second windows at 16 kHz mono across spectrogram and raw-waveform classifiers for TTS and neural vocoder patterns.",
    cannotTell: "Cannot distinguish edited real recordings from clean phone compression, noisy rooms, or loud background music with certainty.",
  },
  {
    name: "Saliency heatmap (Gradient × Input)",
    canTell: "Highlights image regions that contributed most strongly to the vision model output.",
    cannotTell: "Shows model sensitivity, not ground-truth manipulation masks. Salient areas can include hair edges, lighting, or backgrounds.",
  },
  {
    name: "ELA, 2D FFT, and noise residual",
    canTell: "Surfaces JPEG re-compression mismatches, periodic upsampling peaks, and unusually smooth or spliced noise regions.",
    cannotTell: "Filters, portrait blur, resaving through messaging apps, and patterned fabrics trigger similar patterns on genuine photos.",
  },
  {
    name: "Metadata and C2PA marker scan",
    canTell: "Reports EXIF camera fields, known AI software strings, and whether JUMBF/C2PA header bytes are present.",
    cannotTell: `${METADATA_DISCLAIMER} C2PA detection is a header-byte hint only, not cryptographic verification.`,
  },
];

const FAQS = [
  {
    q: "Are VeriLens AI verdicts proof that a file is real or fake?",
    a: `No. ${ESTIMATE_DISCLAIMER} Always corroborate flagged media with source reporting, original files, and human review.`,
  },
  {
    q: "Are uploaded files sent to third-party APIs?",
    a: "Inference runs on the VeriLens server hosting this app using open-weight models cached on disk. Nothing is forwarded to external detection APIs.",
  },
  {
    q: "How long are uploaded files kept?",
    a: BACKEND_DEFAULTS.retentionSummary,
  },
  {
    q: "Are the Starter, Pro, and Enterprise plans paid subscriptions?",
    a: "No. They are local sandbox tiers that exercise real monthly quota metering without collecting payments or credit card details.",
  },
  {
    q: "Why did two models disagree on the sample image above?",
    a: "Different architectures are trained on different generative families. When models disagree strongly, VeriLens surfaces the disagreement as Uncertain instead of forcing a confident verdict.",
  },
];

export function HomePage() {
  const [sample, setSample] = useState<AnalysisResponse | null>(null);
  const [sampleFailed, setSampleFailed] = useState(false);
  const [mediaTab, setMediaTab] = useState("image");

  useEffect(() => {
    fetch("/sample/analysis.json")
      .then((r) => (r.ok ? r.json() : null))
      .then((data) => {
        if (data?.id) setSample(data as AnalysisResponse);
        else setSampleFailed(true);
      })
      .catch(() => setSampleFailed(true));
  }, []);

  const origin = typeof window !== "undefined" ? window.location.origin : "http://127.0.0.1:8000";

  return (
    <div className="mx-auto space-y-16 px-6 py-12" style={{ maxInlineSize: "var(--content-max)" }}>
      {/* 1. Hero: two columns */}
      <section className="grid items-start gap-8 lg:grid-cols-[minmax(0,1fr)_minmax(0,1.2fr)]">
        <div className="space-y-6 pt-2">
          <h1 className="vl-hero-title">Check if an image, video or voice is fake</h1>
          <p className="vl-marketing-body max-w-lg">
            VeriLens AI combines open-weight vision and audio ensembles with classical signal checks so journalists, investigators, and moderation teams can inspect media carefully.
          </p>
          <div className="flex flex-wrap items-center gap-3">
            <Link to="/app/analyze" className="vl-btn vl-btn-primary vl-btn-lg">
              Analyze a file
            </Link>
            <Link to="/api-docs" className="vl-btn vl-btn-secondary vl-btn-lg">
              Read the API docs
            </Link>
          </div>
          <p className="text-[14px] vl-muted">{ESTIMATE_DISCLAIMER}</p>
        </div>

        {/* Real interactive sample output */}
        <div className="grid gap-4 md:grid-cols-[minmax(0,1fr)_280px]">
          <div className="vl-stage p-3 space-y-2">
            <div className="flex items-center justify-between gap-2">
              <Badge tone="neutral">Sample</Badge>
              <span className="text-[12px]" style={{ color: "var(--stage-muted)" }}>
                Original vs attention heatmap
              </span>
            </div>
            {sample?.artifacts.original && sample?.artifacts.heatmap ? (
              <BeforeAfterSlider
                beforeSrc={sample.artifacts.original}
                beforeAlt="Sample portrait original image"
                beforeLabel="Original"
                afterSrc={sample.artifacts.heatmap}
                afterAlt="Sample portrait saliency heatmap"
                afterLabel="Heatmap"
                maxHeight="360px"
              />
            ) : sampleFailed ? (
              <div className="flex h-[260px] flex-col items-center justify-center gap-3 px-4 text-center">
                <p className="text-[14px]" style={{ color: "var(--stage-text)" }}>
                  Sample assets are not bundled in this static build.
                </p>
                <Link to="/app/analyze" className="vl-btn vl-btn-primary vl-btn-sm">
                  Analyze your own file
                </Link>
              </div>
            ) : (
              <Skeleton height="320px" />
            )}
          </div>

          {sample ? (
            <VerdictPanel analysis={sample} isSample compact />
          ) : sampleFailed ? (
            <div className="vl-panel p-5 space-y-2">
              <p className="text-[14px] font-semibold">Live ZeroGPU analysis</p>
              <p className="text-[13px] vl-muted">{ESTIMATE_DISCLAIMER}</p>
            </div>
          ) : (
            <div className="vl-panel p-5 space-y-3">
              <Skeleton height="24px" width="120px" />
              <Skeleton height="36px" width="100px" />
              <Skeleton height="14px" />
              <Skeleton height="14px" />
              <Skeleton height="14px" />
            </div>
          )}
        </div>
      </section>

      <hr className="vl-divider" />

      {/* 2. How it works: 3 real steps */}
      <section aria-labelledby="steps-heading" className="space-y-6">
        <div className="flex flex-wrap items-baseline justify-between gap-4">
          <h2 id="steps-heading" className="vl-page-title">How it works</h2>
          <Link to="/how-it-works" className="text-[15px]">View full pipeline and limits</Link>
        </div>

        <ol className="m-0 grid list-none gap-8 p-0 md:grid-cols-3">
          <li className="space-y-2">
            <span className="vl-tabular text-[14px] font-medium vl-muted">Step 1</span>
            <h3 className="vl-section-title">Upload a file</h3>
            <p className="text-[15px] vl-muted">
              Submit an image (up to {BACKEND_DEFAULTS.maxImageMb} MB), video (up to {BACKEND_DEFAULTS.maxVideoMb} MB), or audio clip (up to {BACKEND_DEFAULTS.maxAudioMb} MB). File hashes are computed immediately via SHA-256.
            </p>
          </li>
          <li className="space-y-2">
            <span className="vl-tabular text-[14px] font-medium vl-muted">Step 2</span>
            <h3 className="vl-section-title">Models and forensic checks</h3>
            <p className="text-[15px] vl-muted">
              The server runs the active vision or audio model ensemble, checks isolated face crops, and generates saliency, ELA, 2D FFT, noise, spectrogram, and metadata artifacts.
            </p>
          </li>
          <li className="space-y-2">
            <span className="vl-tabular text-[14px] font-medium vl-muted">Step 3</span>
            <h3 className="vl-section-title">Inspect the report</h3>
            <p className="text-[15px] vl-muted">
              Review per-model scores, model agreement, warnings, visual overlays, and raw metadata. Export a PDF or JSON report when you need an archived summary.
            </p>
          </li>
        </ol>
      </section>

      <hr className="vl-divider" />

      {/* 3. Image, video and audio tabs */}
      <section aria-labelledby="modalities-heading" className="space-y-6">
        <div className="space-y-2">
          <h2 id="modalities-heading" className="vl-page-title">Image, video and audio inspection</h2>
          <p className="vl-marketing-body max-w-2xl">
            Every media type gets a dedicated viewer on a dark stage alongside the same verdict breakdown.
          </p>
        </div>

        <Tabs
          label="Supported media types"
          value={mediaTab}
          onChange={setMediaTab}
          items={[
            { id: "image", label: "Image" },
            { id: "video", label: "Video" },
            { id: "audio", label: "Audio" },
          ]}
        />

        {mediaTab === "image" && (
          <div className="grid gap-6 md:grid-cols-[minmax(0,1.4fr)_minmax(0,1fr)] items-start">
            <div className="vl-stage p-3 grid grid-cols-2 gap-3">
              <figure className="m-0 space-y-1.5">
                <img
                  src="/sample/annotated.jpg"
                  alt="Sample image showing detected face bounding box"
                  className="block w-full rounded-[6px] border object-cover"
                  style={{ borderColor: "var(--stage-border)" }}
                />
                <figcaption className="text-[12px]" style={{ color: "var(--stage-muted)" }}>
                  Face detection view (real sample output)
                </figcaption>
              </figure>
              <figure className="m-0 space-y-1.5">
                <img
                  src="/sample/ela.png"
                  alt="Sample Error Level Analysis map"
                  className="block w-full rounded-[6px] border object-cover"
                  style={{ borderColor: "var(--stage-border)" }}
                />
                <figcaption className="text-[12px]" style={{ color: "var(--stage-muted)" }}>
                  Error Level Analysis view (real sample output)
                </figcaption>
              </figure>
            </div>
            <div className="space-y-3">
              <h3 className="vl-section-title">Inspect single images and face crops</h3>
              <p className="text-[15px] vl-muted">
                Compare Original, Faces, Heatmap, ELA, FFT, and Noise views with zoom, pan, and a before/after slider. Formats: {BACKEND_DEFAULTS.allowedImageExtensions.join(", ")}.
              </p>
              <Link to="/app/analyze" className="vl-btn vl-btn-secondary">
                Try image analysis
              </Link>
            </div>
          </div>
        )}

        {mediaTab === "video" && (
          <div className="grid gap-6 md:grid-cols-[minmax(0,1.4fr)_minmax(0,1fr)] items-start">
            <div className="vl-panel p-6 space-y-3">
              <p className="text-[14px] font-medium">Real video screenshot pending capture</p>
              <p className="text-[14px] vl-muted">
                No verified video clip is bundled in the public sample directory yet. When you upload a video ({BACKEND_DEFAULTS.allowedVideoExtensions.join(", ")}), VeriLens decodes frames via PyAV, re-scores isolated faces, plots a clickable risk timeline, and runs the 3-model audio ensemble on any embedded voice track.
              </p>
            </div>
            <div className="space-y-3">
              <h3 className="vl-section-title">Temporal risk and embedded audio</h3>
              <p className="text-[15px] vl-muted">
                Spot short manipulated segments with mean, 90th-percentile, and peak frame scores, plus a face-detection track strip across sampled frames.
              </p>
              <Link to="/app/analyze" className="vl-btn vl-btn-secondary">
                Try video analysis
              </Link>
            </div>
          </div>
        )}

        {mediaTab === "audio" && (
          <div className="grid gap-6 md:grid-cols-[minmax(0,1.4fr)_minmax(0,1fr)] items-start">
            <div className="vl-panel p-6 space-y-3">
              <p className="text-[14px] font-medium">Real audio screenshot pending capture</p>
              <p className="text-[14px] vl-muted">
                No verified audio sample is bundled in the public sample directory yet. Uploaded clips ({BACKEND_DEFAULTS.allowedAudioExtensions.join(", ")}) are resampled to 16 kHz mono and scored across overlapping 4-second windows by AST ASVspoof5, Wav2Vec2 XLSR-53, and Wav2Vec2 v2, with Mel spectrogram and waveform views.
              </p>
            </div>
            <div className="space-y-3">
              <h3 className="vl-section-title">Voice spoof checks across segments</h3>
              <p className="text-[15px] vl-muted">
                Inspect segment-level risk bars alongside playback when inspecting a fresh upload, and review disagreement warnings when detectors conflict.
              </p>
              <Link to="/app/analyze" className="vl-btn vl-btn-secondary">
                Try audio analysis
              </Link>
            </div>
          </div>
        )}
      </section>

      <hr className="vl-divider" />

      {/* 4. What the evidence shows */}
      <section aria-labelledby="evidence-heading" className="space-y-6">
        <h2 id="evidence-heading" className="vl-page-title">What the evidence shows</h2>
        <div className="vl-panel overflow-hidden">
          <div className="vl-table-wrap">
            <table className="vl-table">
              <caption className="visually-hidden">Each forensic check, what it can tell you, and its limitation</caption>
              <thead>
                <tr>
                  <th scope="col">Check</th>
                  <th scope="col">What it can tell you</th>
                  <th scope="col">What it cannot tell you</th>
                </tr>
              </thead>
              <tbody>
                {EVIDENCE_CHECKS.map((row) => (
                  <tr key={row.name}>
                    <th scope="row" className="font-medium">{row.name}</th>
                    <td data-label="What it can tell you">{row.canTell}</td>
                    <td data-label="What it cannot tell you" className="vl-muted">{row.cannotTell}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </section>

      <hr className="vl-divider" />

      {/* 5. API code tabs */}
      <section aria-labelledby="api-heading" className="grid gap-8 lg:grid-cols-[minmax(0,1fr)_minmax(0,1.3fr)] items-start">
        <div className="space-y-4">
          <h2 id="api-heading" className="vl-page-title">Automate checks with the REST API</h2>
          <p className="vl-marketing-body">
            Create an API key in the workspace and call <code className="vl-mono text-[15px]">/api/v1/analyze/image</code>, <code className="vl-mono text-[15px]">/video</code>, or <code className="vl-mono text-[15px]">/audio</code>.
          </p>
          <div className="flex flex-wrap gap-2">
            <Link to="/api-docs" className="vl-btn vl-btn-secondary">Read API docs</Link>
            <Link to="/app/api-keys" className="vl-btn vl-btn-quiet">Manage API keys</Link>
          </div>
        </div>

        <CodeTabs
          title="POST /api/v1/analyze/image"
          snippets={{
            curl: `curl -X POST ${origin}/api/v1/analyze/image \\
  -H "Authorization: Bearer vl_live_your_key_prefix..." \\
  -F "file=@portrait.jpg"`,
            python: `import requests

response = requests.post(
    "${origin}/api/v1/analyze/image",
    headers={"Authorization": "Bearer vl_live_your_key_prefix..."},
    files={"file": open("portrait.jpg", "rb")},
)
data = response.json()
print(data["verdict"], data["fake_probability"], data["sha256_hash"])`,
            js: `const form = new FormData();
form.append("file", fileInput.files[0]);

const response = await fetch("${origin}/api/v1/analyze/image", {
  method: "POST",
  headers: { Authorization: "Bearer vl_live_your_key_prefix..." },
  body: form,
});
const data = await response.json();
console.log(data.verdict, data.fake_probability);`,
          }}
        />
      </section>

      <hr className="vl-divider" />

      {/* 6. Privacy and file retention */}
      <section aria-labelledby="privacy-heading" className="grid gap-6 md:grid-cols-[minmax(0,1fr)_minmax(0,1.4fr)]">
        <h2 id="privacy-heading" className="vl-page-title">Privacy and file retention</h2>
        <div className="space-y-3 text-[15px] vl-muted">
          <p>{BACKEND_DEFAULTS.retentionSummary}</p>
          <p>
            Default limits from backend configuration: {BACKEND_DEFAULTS.maxImageMb} MB images, {BACKEND_DEFAULTS.maxVideoMb} MB videos, {BACKEND_DEFAULTS.maxAudioMb} MB audio clips, and {BACKEND_DEFAULTS.maxImagePixels.toLocaleString()} max image pixels.
          </p>
          <Link to="/privacy">Read the draft privacy policy</Link>
        </div>
      </section>

      <hr className="vl-divider" />

      {/* 7. FAQ accordion + final CTA */}
      <section aria-labelledby="faq-heading" className="mx-auto max-w-3xl space-y-6">
        <h2 id="faq-heading" className="vl-page-title">Frequently asked questions</h2>
        <div className="vl-accordion">
          {FAQS.map((item) => (
            <details key={item.q}>
              <summary>
                <ChevronDown size={16} className="vl-acc-chevron" aria-hidden="true" />
                <span>{item.q}</span>
              </summary>
              <div className="vl-acc-body">{item.a}</div>
            </details>
          ))}
        </div>
      </section>

      <section className="vl-panel flex flex-col items-start justify-between gap-4 p-8 sm:flex-row sm:items-center">
        <div className="space-y-1">
          <h2 className="vl-section-title">Inspect a file now</h2>
          <p className="text-[15px] vl-muted">
            Upload an image, video, or audio clip and review the full evidence report.
          </p>
        </div>
        <div className="flex flex-wrap gap-2">
          <Link to="/app/analyze" className="vl-btn vl-btn-primary">Analyze a file</Link>
          <Link to="/signup" className="vl-btn vl-btn-secondary">
            Create free account
          </Link>
        </div>
      </section>
    </div>
  );
}
