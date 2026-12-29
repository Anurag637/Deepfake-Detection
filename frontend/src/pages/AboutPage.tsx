import { ExternalLink, ShieldAlert, ShieldCheck, User } from "lucide-react";

export function AboutPage() {
  return (
    <div className="space-y-6">
      <header className="surface-card p-6">
        <h1 id="main-heading" tabIndex={-1} className="text-2xl font-bold">
          About VeriLens AI
        </h1>
        <p className="mt-2 max-w-3xl text-sm leading-relaxed" style={{ color: "var(--text-secondary)" }}>
          VeriLens AI is the upgraded v2.0 edition of{" "}
          <strong style={{ color: "var(--text-primary)" }}>Anurag637/Deepfake-Detection</strong>.
          What started as a first-year 2-layer grayscale Keras CNN prototype has been re-architected into a full-stack, multimodal digital forensics platform combining CVPR 2025 Vision Transformers, SigLIP-512, Swin, Wav2Vec2 audio spoof detection, classical signal forensics, explainability heatmaps, SQLite case management, and PDF reporting.
        </p>
      </header>

      <div className="grid gap-5 lg:grid-cols-2">
        <section className="surface-card space-y-3 p-5">
          <h2 className="flex items-center gap-2 text-base font-semibold">
            <ShieldCheck size={17} style={{ color: "var(--tone-safe)" }} aria-hidden="true" />
            Detection Architecture
          </h2>
          <ul className="space-y-2 text-xs leading-relaxed" style={{ color: "var(--text-secondary)" }}>
            <li>
              <strong>Multi-Architecture Vision Ensemble:</strong> Combines{" "}
              <code>CommunityForensics-DeepfakeDet-ViT</code> (CVPR 2025, 4,803 generators),{" "}
              <code>SigLIP-512</code>, <code>ViT-v2</code>, and <code>Swin-SDXL</code> to reduce single-dataset blind spots.
            </li>
            <li>
              <strong>Localized Face-Swap Forensics:</strong> Detects faces via OpenCV YuNet CNN (with Haar cascade fallback) and independently re-scores each padded face crop.
            </li>
            <li>
              <strong>Classical Digital Forensics:</strong> Computes JPEG Error Level Analysis (ELA), 2D FFT radial power spectrum & periodic peak checks, high-pass noise residual consistency, and EXIF/C2PA/AI-software marker scanning.
            </li>
            <li>
              <strong>Explainability:</strong> Generates real PyTorch Gradient×Input saliency overlays highlighting image patches driving the neural prediction.
            </li>
            <li>
              <strong>Audio & Temporal Video:</strong> Uses PyAV (zero external FFmpeg required) for adaptive video frame sampling and 16 kHz audio extraction scored by <code>Wav2Vec2</code>.
            </li>
          </ul>
        </section>

        <section className="surface-card space-y-3 p-5">
          <h2 className="flex items-center gap-2 text-base font-semibold">
            <ShieldAlert size={17} style={{ color: "var(--tone-warn)" }} aria-hidden="true" />
            Responsible Use & Known Limitations
          </h2>
          <ul className="space-y-2 text-xs leading-relaxed" style={{ color: "var(--text-secondary)" }}>
            <li>All predictions are <strong>probabilistic risk estimates</strong>, never standalone proof of authenticity or forgery.</li>
            <li>Aggressive social-media re-compression, low resolution, motion blur, or extreme lighting can degrade both neural and classical signals.</li>
            <li>Unseen next-generation image/video/voice models may cause false negatives; ensemble agreement helps highlight uncertainty (<em>Inconclusive</em> verdict).</li>
            <li>All media processing stays local on your machine — no uploaded media leaves your server.</li>
          </ul>
        </section>
      </div>

      <section className="surface-card flex flex-wrap items-center justify-between gap-4 p-5">
        <div className="flex items-center gap-3.5">
          <span
            className="flex h-12 w-12 items-center justify-center rounded-xl"
            style={{ background: "var(--accent-soft)", color: "var(--accent)" }}
            aria-hidden="true"
          >
            <User size={22} />
          </span>
          <div>
            <h2 className="text-base font-semibold">Anurag Pandey</h2>
            <p className="text-xs" style={{ color: "var(--text-muted)" }}>
              Author · Machine Learning & Computer Vision
            </p>
          </div>
        </div>
        <a
          href="https://github.com/Anurag637/Deepfake-Detection"
          target="_blank"
          rel="noreferrer"
          className="btn-ghost"
        >
          GitHub Repository <ExternalLink size={14} aria-hidden="true" />
        </a>
      </section>
    </div>
  );
}
