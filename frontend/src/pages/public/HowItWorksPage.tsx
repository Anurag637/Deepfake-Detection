import { ArrowRight } from "lucide-react";
import { BACKEND_DEFAULTS, ESTIMATE_DISCLAIMER } from "../../lib/constants";
import { Link } from "../../lib/router";

const PIPELINE = [
  {
    step: "1",
    title: "Ingest and validate",
    detail: `Checks file extension, non-empty payload, upload size (${BACKEND_DEFAULTS.maxImageMb} MB image, ${BACKEND_DEFAULTS.maxVideoMb} MB video, ${BACKEND_DEFAULTS.maxAudioMb} MB audio), Pillow image verification, and max pixel limit (${BACKEND_DEFAULTS.maxImagePixels.toLocaleString()} px). Computes SHA-256 on original bytes.`,
  },
  {
    step: "2",
    title: "Face and frame extraction",
    detail: "Images and sampled video frames run through OpenCV YuNet face detection (with Haar fallback on OpenCV 4.x). Detected faces are padded and cropped for separate scoring. Video and audio decoding uses PyAV.",
  },
  {
    step: "3",
    title: "Neural ensemble scoring",
    detail: "Active vision models score full frames and face crops; active audio models score overlapping 4-second windows at 16 kHz mono. Individual scores are combined with weighted fusion and agreement tracking.",
  },
  {
    step: "4",
    title: "Classical forensic checks",
    detail: "Computes JPEG Error Level Analysis (ELA), 2D FFT spectrum checks, high-pass noise residual statistics, acoustic spectral metrics, EXIF fields, AI software markers, and JUMBF/C2PA header-byte hints.",
  },
  {
    step: "5",
    title: "Estimate and report",
    detail: `Reports risk probability, agreement across active models, warnings, and exportable PDF/JSON summaries. ${ESTIMATE_DISCLAIMER}`,
  },
];

const UNRELIABLE = [
  "Images saved multiple times through messaging apps (WhatsApp, Telegram, Instagram) or cropped screenshots.",
  "Very low-resolution images, heavy motion blur, or dark/noisy webcam lighting.",
  "Brand-new generative image, video, or voice models released after the open-weight detectors were trained.",
  "Short audio clips under 2 seconds, heavy background music, clipping, or narrow-band phone calls.",
  "Synthetic media generated with non-human styles where face detectors cannot isolate faces.",
  "Single-model runs when other detectors are disabled or fail to load.",
];

export function HowItWorksPage() {
  return (
    <div className="mx-auto max-w-4xl space-y-12 px-6 py-12">
      <header className="space-y-3">
        <h1 className="vl-page-title">How VeriLens AI works</h1>
        <p className="vl-marketing-body">
          A transparent five-stage pipeline combining pretrained open-weight classifiers with classical signal checks. No hidden scoring services are called.
        </p>
      </header>

      {/* Pipeline diagram */}
      <section aria-labelledby="pipeline-heading" className="space-y-4">
        <h2 id="pipeline-heading" className="vl-section-title">Detection pipeline</h2>
        <ol className="m-0 list-none space-y-0 p-0 vl-panel overflow-hidden">
          {PIPELINE.map((item, idx) => (
            <li
              key={item.step}
              className="flex gap-4 p-5"
              style={idx > 0 ? { borderBlockStart: "1px solid var(--border)" } : undefined}
            >
              <span
                className="vl-tabular flex h-7 w-7 shrink-0 items-center justify-center rounded-[6px] border text-[13px] font-semibold"
                style={{ borderColor: "var(--border)", background: "var(--bg)" }}
                aria-hidden="true"
              >
                {item.step}
              </span>
              <div className="space-y-1">
                <h3 className="text-[16px] font-semibold flex items-center gap-2">
                  <span>{item.title}</span>
                  {idx < PIPELINE.length - 1 && (
                    <ArrowRight size={14} className="vl-muted hidden sm:inline" aria-hidden="true" />
                  )}
                </h3>
                <p className="text-[15px] vl-muted">{item.detail}</p>
              </div>
            </li>
          ))}
        </ol>
      </section>

      {/* Fusion & verdict note */}
      <section aria-labelledby="fusion-heading" className="space-y-3">
        <h2 id="fusion-heading" className="vl-section-title">How verdicts are computed</h2>
        <p className="text-[15px] vl-muted">
          For images, fusion weights the vision ensemble, isolated face crops (when detected), and classical signal heuristics. For videos, dominant-risk fusion prevents clean or unrecognized audio from hiding strong visual manipulation signals. For audio, a disagreement-safe floor prevents an older detector from silencing a strong synthetic warning from a newer detector.
        </p>
        <p className="text-[15px] vl-muted">
          Verdicts are displayed in plain terms: <strong style={{ color: "var(--text)" }}>Likely fake</strong>, <strong style={{ color: "var(--text)" }}>Likely real</strong>, or <strong style={{ color: "var(--text)" }}>Uncertain</strong>. When active models disagree sharply, VeriLens marks the result Uncertain rather than overstating confidence.
        </p>
      </section>

      {/* When results are unreliable */}
      <section aria-labelledby="limits-heading" className="space-y-3">
        <h2 id="limits-heading" className="vl-section-title">When results are unreliable</h2>
        <ul className="m-0 list-disc space-y-2 pl-5 text-[15px] vl-muted">
          {UNRELIABLE.map((item) => (
            <li key={item}>{item}</li>
          ))}
        </ul>
      </section>

      <div className="flex flex-wrap gap-3">
        <Link to="/models" className="vl-btn vl-btn-secondary">Inspect the model registry</Link>
        <Link to="/app/analyze" className="vl-btn vl-btn-primary">Analyze a file</Link>
      </div>
    </div>
  );
}
