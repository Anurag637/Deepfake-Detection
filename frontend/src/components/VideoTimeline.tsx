import { Activity, Film } from "lucide-react";
import {
  Area,
  AreaChart,
  CartesianGrid,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { TemporalAnalysis } from "../types/api";

export function VideoTimeline({ temporal }: { temporal: TemporalAnalysis }) {
  const chartData = temporal.frames.map((f) => ({
    time: Number(f.timestamp_sec.toFixed(1)),
    fakePct: Math.round(f.fake_probability * 1000) / 10,
    facePct: f.face_fake_probability !== null ? Math.round(f.face_fake_probability * 1000) / 10 : null,
    faceDetected: f.face_detected,
    sharpness: f.sharpness,
  }));

  const keyframes = temporal.frames.filter((f) => Boolean(f.keyframe_artifact));

  return (
    <div className="surface-card p-5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="flex items-center gap-2 text-base font-semibold">
            <Activity size={17} style={{ color: "var(--accent)" }} aria-hidden="true" />
            Temporal Deepfake Probability Timeline
          </h2>
          <p className="mt-0.5 text-xs" style={{ color: "var(--text-muted)" }}>
            Frame-by-frame risk curve across {temporal.duration_sec.toFixed(1)}s ({temporal.frames_sampled} sampled frames from ~{temporal.total_frames_estimate} total at {temporal.source_fps} FPS).
          </p>
        </div>
      </div>

      {/* KPI Strip */}
      <div className="mt-4 grid grid-cols-2 gap-3 sm:grid-cols-4 lg:grid-cols-6">
        {[
          { label: "Mean Risk", val: `${(temporal.mean_fake_prob * 100).toFixed(1)}%` },
          { label: "P90 Risk", val: `${(temporal.p90_fake_prob * 100).toFixed(1)}%` },
          { label: "Peak Risk", val: `${(temporal.max_fake_prob * 100).toFixed(1)}%` },
          { label: "Peak At", val: `${temporal.peak_timestamp_sec.toFixed(1)}s` },
          { label: "Flagged Frames", val: `${(temporal.fake_frame_ratio * 100).toFixed(0)}%` },
          { label: "Flicker Index", val: temporal.temporal_flicker_score.toFixed(3) },
        ].map((kpi) => (
          <div key={kpi.label} className="surface-subtle p-3">
            <p className="text-[11px] font-medium" style={{ color: "var(--text-muted)" }}>
              {kpi.label}
            </p>
            <p className="mt-0.5 font-mono text-base font-semibold">{kpi.val}</p>
          </div>
        ))}
      </div>

      {/* Chart */}
      <div className="mt-4 h-[260px] w-full" aria-label="Temporal manipulation probability chart">
        <ResponsiveContainer width="100%" height="100%">
          <AreaChart data={chartData} margin={{ top: 10, right: 16, left: -12, bottom: 0 }}>
            <defs>
              <linearGradient id="vlFakeGrad" x1="0" y1="0" x2="0" y2="1">
                <stop offset="5%" stopColor="#ef4444" stopOpacity={0.35} />
                <stop offset="95%" stopColor="#ef4444" stopOpacity={0.02} />
              </linearGradient>
            </defs>
            <CartesianGrid strokeDasharray="3 3" stroke="var(--border-subtle)" />
            <XAxis
              dataKey="time"
              unit="s"
              tick={{ fill: "var(--text-muted)", fontSize: 11 }}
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
              formatter={(value: unknown, name: unknown) => [
                `${value}%`,
                name === "fakePct" ? "Frame Fake Prob" : "Face Crop Prob",
              ]}
              labelFormatter={(l) => `Timestamp: ${l}s`}
            />
            <ReferenceLine y={55} stroke="#ef4444" strokeDasharray="4 4" label={{ value: "Flag", fill: "#ef4444", fontSize: 10 }} />
            <ReferenceLine y={35} stroke="#f59e0b" strokeDasharray="4 4" />
            <Area
              type="monotone"
              dataKey="fakePct"
              stroke="#ef4444"
              strokeWidth={2}
              fill="url(#vlFakeGrad)"
              dot={{ r: 3, fill: "#ef4444" }}
            />
            <Area
              type="monotone"
              dataKey="facePct"
              stroke="#38bdf8"
              strokeWidth={1.6}
              fill="none"
              connectNulls
            />
          </AreaChart>
        </ResponsiveContainer>
      </div>

      {/* Keyframe Filmstrip */}
      {keyframes.length > 0 && (
        <div className="mt-5 border-t pt-4" style={{ borderColor: "var(--border-subtle)" }}>
          <h3 className="flex items-center gap-1.5 text-sm font-semibold">
            <Film size={15} style={{ color: "var(--accent)" }} aria-hidden="true" />
            Extracted Keyframes ({keyframes.length})
          </h3>
          <div className="mt-3 grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6">
            {keyframes.map((kf) => {
              const isPeak = kf.timestamp_sec === temporal.peak_timestamp_sec;
              const tone =
                kf.fake_probability >= 0.55
                  ? "var(--tone-danger)"
                  : kf.fake_probability >= 0.35
                    ? "var(--tone-warn)"
                    : "var(--tone-safe)";
              return (
                <figure
                  key={kf.frame_index}
                  className="surface-subtle overflow-hidden"
                  style={isPeak ? { borderColor: "var(--tone-danger)", borderWidth: "2px" } : undefined}
                >
                  <img
                    src={kf.keyframe_artifact!}
                    alt={`Keyframe at ${kf.timestamp_sec} seconds`}
                    className="aspect-video w-full object-cover"
                  />
                  <figcaption className="flex items-center justify-between px-2 py-1.5 font-mono text-[11px]">
                    <span>
                      {kf.timestamp_sec.toFixed(1)}s{isPeak ? " ★" : ""}
                    </span>
                    <span className="font-semibold" style={{ color: tone }}>
                      {(kf.fake_probability * 100).toFixed(0)}%
                    </span>
                  </figcaption>
                </figure>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
}
