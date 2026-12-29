import { useRef, useState } from "react";
import type { AnalysisResponse } from "../../types/api";

export interface AudioEvidenceViewerProps {
  analysis: AnalysisResponse;
  localAudioUrl?: string | null;
}

export function AudioEvidenceViewer({ analysis, localAudioUrl }: AudioEvidenceViewerProps) {
  const audio = analysis.audio_forensics;
  const audioRef = useRef<HTMLAudioElement>(null);
  const [currentSec, setCurrentSec] = useState(0);

  if (!audio) return null;

  const duration = Math.max(0.1, audio.duration_sec);
  const playPct = Math.min(100, Math.max(0, (currentSec / duration) * 100));

  const seekTo = (sec: number) => {
    setCurrentSec(sec);
    if (audioRef.current && localAudioUrl) {
      audioRef.current.currentTime = sec;
      void audioRef.current.play().catch(() => {});
    }
  };

  return (
    <section className="vl-stage p-4 space-y-4" aria-label="Audio evidence viewer">
      <div className="flex flex-wrap items-center justify-between gap-2 text-[13px]">
        <span className="font-medium" style={{ color: "var(--stage-text)" }}>
          Audio evidence ({audio.duration_sec.toFixed(2)}s · {audio.sample_rate} Hz · {audio.channels} ch)
        </span>
        <span className="vl-tabular" style={{ color: "var(--stage-muted)" }}>
          Codec: {(audio.codec || "unknown").toLowerCase()}
        </span>
      </div>

      {localAudioUrl ? (
        <audio
          ref={audioRef}
          src={localAudioUrl}
          controls
          onTimeUpdate={(e) => setCurrentSec(e.currentTarget.currentTime)}
          className="w-full"
        />
      ) : (
        <p className="text-[12px]" style={{ color: "var(--stage-muted)" }}>
          The raw audio file is deleted after processing, so playback is unavailable for saved records. Select any segment below to inspect risk windows alongside the waveform and spectrogram.
        </p>
      )}

      {/* Waveform with synced playhead */}
      {audio.artifacts.waveform && (
        <div className="space-y-1.5">
          <div className="relative overflow-hidden rounded-[6px] border" style={{ borderColor: "var(--stage-border)" }}>
            <img
              src={audio.artifacts.waveform}
              alt="Audio waveform amplitude with shaded risk regions"
              className="block w-full"
            />
            {localAudioUrl && (
              <div
                className="pointer-events-none absolute inset-y-0 w-px"
                style={{ left: `${playPct}%`, background: "var(--stage-text)" }}
                aria-hidden="true"
              />
            )}
          </div>
          <p className="text-[12px]" style={{ color: "var(--stage-muted)" }}>
            Waveform: amplitude envelope with higher-risk segments shaded. Limit: loud background music or clipping can distort speech cues.
          </p>
        </div>
      )}

      {/* Spectrogram with synced playhead */}
      {audio.artifacts.spectrogram && (
        <div className="space-y-1.5">
          <div className="relative overflow-hidden rounded-[6px] border" style={{ borderColor: "var(--stage-border)" }}>
            <img
              src={audio.artifacts.spectrogram}
              alt="Log-Mel spectrogram of audio clip"
              className="block w-full"
            />
            {localAudioUrl && (
              <div
                className="pointer-events-none absolute inset-y-0 w-px"
                style={{ left: `${playPct}%`, background: "var(--stage-text)" }}
                aria-hidden="true"
              />
            )}
          </div>
          <p className="text-[12px]" style={{ color: "var(--stage-muted)" }}>
            Spectrogram: frequency energy on a Mel scale over time. Limit: low-bitrate codecs (MP3, WhatsApp opus) naturally cut high frequencies.
          </p>
        </div>
      )}

      {/* Clickable segment score strip */}
      {audio.segments.length > 0 && (
        <div className="space-y-2 pt-2" style={{ borderBlockStart: "1px solid var(--stage-border)" }}>
          <p className="text-[13px] font-medium" style={{ color: "var(--stage-text)" }}>
            Segment risk strip
          </p>
          <div className="flex flex-wrap gap-2">
            {audio.segments.map((seg) => {
              const pct = seg.fake_probability * 100;
              const isActive = currentSec >= seg.start_sec && currentSec < seg.end_sec;
              const toneColor =
                pct >= 55 ? "var(--fake)" : pct >= 35 ? "var(--uncertain)" : "var(--real)";
              return (
                <button
                  key={seg.segment_index}
                  type="button"
                  onClick={() => seekTo(seg.start_sec)}
                  className="flex flex-col items-start rounded-[6px] border px-3 py-2 text-start cursor-pointer"
                  style={{
                    borderColor: isActive ? "var(--stage-text)" : toneColor,
                    background: isActive ? "var(--stage-border)" : "transparent",
                    minInlineSize: "108px",
                  }}
                >
                  <span className="vl-tabular text-[12px]" style={{ color: "var(--stage-muted)" }}>
                    {seg.start_sec.toFixed(1)}–{seg.end_sec.toFixed(1)}s
                  </span>
                  <span className="vl-tabular text-[14px] font-semibold" style={{ color: toneColor }}>
                    {pct.toFixed(0)}% risk
                  </span>
                </button>
              );
            })}
          </div>
        </div>
      )}
    </section>
  );
}
