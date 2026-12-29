import { AudioLines } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { AudioForensicsResult } from "../types/api";

export function AudioForensicsView({ audio }: { audio: AudioForensicsResult }) {
  const segData = audio.segments.map((s) => ({
    label: `${s.start_sec.toFixed(1)}-${s.end_sec.toFixed(1)}s`,
    fakePct: Math.round(s.fake_probability * 1000) / 10,
    rmsDb: s.rms_db,
    isSilent: s.is_silent,
  }));

  return (
    <div className="surface-card space-y-5 p-5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="flex items-center gap-2 text-base font-semibold">
            <AudioLines size={17} style={{ color: "var(--accent)" }} aria-hidden="true" />
            Audio & Voice Spoof Forensics
          </h2>
          <p className="mt-0.5 text-xs" style={{ color: "var(--text-muted)" }}>
            {audio.duration_sec.toFixed(2)}s · {audio.sample_rate} Hz source · {audio.channels}ch · Codec: {(audio.codec || "unknown").toUpperCase()}
          </p>
        </div>
      </div>

      {/* Visual Spectrogram & Waveform */}
      <div className="grid gap-4 lg:grid-cols-2">
        {audio.artifacts.spectrogram && (
          <figure className="surface-subtle overflow-hidden p-2">
            <img
              src={audio.artifacts.spectrogram}
              alt="Log-Mel spectrogram of audio track"
              className="w-full rounded-lg"
            />
            <figcaption className="mt-1.5 text-center text-[11px]" style={{ color: "var(--text-muted)" }}>
              Log-Mel Spectrogram (inspect high-frequency cutoff & vocoder harmonics)
            </figcaption>
          </figure>
        )}
        {audio.artifacts.waveform && (
          <figure className="surface-subtle overflow-hidden p-2">
            <img
              src={audio.artifacts.waveform}
              alt="Audio waveform with spoof risk shaded regions"
              className="w-full rounded-lg"
            />
            <figcaption className="mt-1.5 text-center text-[11px]" style={{ color: "var(--text-muted)" }}>
              Waveform Amplitude (amber/red shading indicates elevated spoof windows)
            </figcaption>
          </figure>
        )}
      </div>

      {/* Segment Probability Bar Chart */}
      {segData.length > 0 && (
        <div>
          <h3 className="mb-2 text-sm font-semibold">Sliding-Window Spoof Probability</h3>
          <div className="h-[210px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={segData} margin={{ top: 8, right: 12, left: -12, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="var(--border-subtle)" />
                <XAxis
                  dataKey="label"
                  tick={{ fill: "var(--text-muted)", fontSize: 10 }}
                  stroke="var(--border-subtle)"
                />
                <YAxis
                  domain={[0, 100]}
                  unit="%"
                  tick={{ fill: "var(--text-muted)", fontSize: 11 }}
                  stroke="var(--border-subtle)"
                />
                <Tooltip
                  contentStyle={{
                    background: "var(--bg-surface)",
                    border: "1px solid var(--border-subtle)",
                    borderRadius: "0.6rem",
                    fontSize: "12px",
                    color: "var(--text-primary)",
                  }}
                  formatter={(v: unknown) => [`${v}%`, "Spoof Probability"]}
                />
                <ReferenceLine y={55} stroke="#ef4444" strokeDasharray="4 4" />
                <Bar dataKey="fakePct" radius={[6, 6, 0, 0]}>
                  {segData.map((entry, idx) => (
                    <Cell
                      key={idx}
                      fill={
                        entry.fakePct >= 55
                          ? "#ef4444"
                          : entry.fakePct >= 35
                            ? "#f59e0b"
                            : "#10b981"
                      }
                    />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}

      {/* Acoustic Indicators */}
      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
        {audio.indicators.map((ind) => (
          <div key={ind.name} className="surface-subtle p-3">
            <div className="flex items-center justify-between gap-2">
              <span className="text-xs font-semibold">{ind.name}</span>
              <span
                className="font-mono text-xs font-semibold"
                style={{
                  color:
                    ind.status === "anomalous"
                      ? "var(--tone-danger)"
                      : ind.status === "elevated"
                        ? "var(--tone-warn)"
                        : "var(--text-secondary)",
                }}
              >
                {ind.value} {ind.unit}
              </span>
            </div>
            <p className="mt-1 text-[11px] leading-relaxed" style={{ color: "var(--text-muted)" }}>
              {ind.interpretation}
            </p>
          </div>
        ))}
      </div>
    </div>
  );
}
