import { useRef, useState } from "react";
import {
  CartesianGrid,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { AnalysisResponse } from "../../types/api";

export interface VideoEvidenceViewerProps {
  analysis: AnalysisResponse;
  localVideoUrl?: string | null;
}

export function VideoEvidenceViewer({ analysis, localVideoUrl }: VideoEvidenceViewerProps) {
  const temporal = analysis.temporal;
  const videoRef = useRef<HTMLVideoElement>(null);
  const [selectedIdx, setSelectedIdx] = useState<number>(() => {
    if (!temporal || temporal.frames.length === 0) return 0;
    const peakIdx = temporal.frames.findIndex(
      (f) => f.timestamp_sec === temporal.peak_timestamp_sec
    );
    return peakIdx >= 0 ? peakIdx : 0;
  });

  if (!temporal) return null;

  const frames = temporal.frames;
  const activeFrame = frames[selectedIdx] ?? frames[0];
  const keyframes = frames.filter((f) => Boolean(f.keyframe_artifact));
  const flaggedFrames = frames.filter((f) => f.fake_probability >= 0.5);

  const chartData = frames.map((f, idx) => ({
    idx,
    time: Number(f.timestamp_sec.toFixed(1)),
    riskPct: Math.round(f.fake_probability * 1000) / 10,
    facePct:
      f.face_fake_probability !== null
        ? Math.round(f.face_fake_probability * 1000) / 10
        : null,
    faceCount: f.face_count,
  }));

  const jumpToFrame = (idx: number, sec: number) => {
    setSelectedIdx(idx);
    if (videoRef.current && localVideoUrl) {
      videoRef.current.currentTime = sec;
    }
  };

  return (
    <section className="vl-stage p-4 space-y-4" aria-label="Video evidence viewer">
      {/* Player or peak keyframe stage */}
      {localVideoUrl ? (
        <video
          ref={videoRef}
          src={localVideoUrl}
          controls
          playsInline
          className="block max-h-[460px] w-full rounded-[6px] border"
          style={{ borderColor: "var(--stage-border)", background: "#000" }}
        />
      ) : (
        <div className="space-y-2">
          {(activeFrame?.keyframe_artifact || analysis.artifacts.annotated || analysis.artifacts.original) && (
            <img
              src={
                activeFrame?.keyframe_artifact ||
                analysis.artifacts.annotated ||
                analysis.artifacts.original
              }
              alt={`Sampled frame at ${activeFrame?.timestamp_sec ?? 0} seconds`}
              className="block max-h-[440px] w-full rounded-[6px] border object-contain"
              style={{ borderColor: "var(--stage-border)" }}
            />
          )}
          <p className="text-[12px]" style={{ color: "var(--stage-muted)" }}>
            The raw video file is deleted after processing for storage hygiene, so playback is unavailable for saved records. Select any point on the timeline or strip below to inspect extracted keyframes.
          </p>
        </div>
      )}

      {/* Clickable score timeline */}
      <div className="space-y-2">
        <div className="flex flex-wrap items-center justify-between gap-2 text-[13px]">
          <span className="font-medium" style={{ color: "var(--stage-text)" }}>
            Frame risk timeline ({temporal.frames_sampled} frames across {temporal.duration_sec.toFixed(1)}s)
          </span>
          <span className="vl-tabular text-[12px]" style={{ color: "var(--stage-muted)" }}>
            Mean {(temporal.mean_fake_prob * 100).toFixed(1)}% · Peak{" "}
            {(temporal.max_fake_prob * 100).toFixed(1)}% at {temporal.peak_timestamp_sec.toFixed(1)}s
          </span>
        </div>

        <div className="h-[220px] w-full">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart
              data={chartData}
              margin={{ top: 8, right: 12, left: -16, bottom: 0 }}
              onClick={(state) => {
                const idx = state?.activeTooltipIndex;
                if (typeof idx === "number" && frames[idx]) {
                  jumpToFrame(idx, frames[idx].timestamp_sec);
                }
              }}
            >
              <CartesianGrid stroke="#2A343F" strokeDasharray="3 3" />
              <XAxis
                dataKey="time"
                unit="s"
                tick={{ fill: "#9AA8B6", fontSize: 12 }}
                stroke="#2A343F"
              />
              <YAxis
                domain={[0, 100]}
                unit="%"
                tick={{ fill: "#9AA8B6", fontSize: 12 }}
                stroke="#2A343F"
              />
              <Tooltip
                contentStyle={{
                  background: "#171E26",
                  border: "1px solid #2A343F",
                  borderRadius: "6px",
                  fontSize: "13px",
                  color: "#E8EDF2",
                }}
                formatter={(value: unknown, name: unknown) => [
                  `${value}%`,
                  name === "riskPct" ? "Frame risk" : "Face crop risk",
                ]}
                labelFormatter={(l) => `${l}s`}
              />
              <ReferenceLine y={55} stroke="#FF7B80" strokeDasharray="4 4" />
              <Line
                type="monotone"
                dataKey="riskPct"
                stroke="#FF7B80"
                strokeWidth={2}
                dot={{ r: 3, fill: "#FF7B80" }}
                isAnimationActive={false}
              />
              <Line
                type="monotone"
                dataKey="facePct"
                stroke="#7C93FF"
                strokeWidth={1.5}
                dot={false}
                connectNulls
                isAnimationActive={false}
              />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Flagged frames strip & face track */}
      <div className="space-y-2 pt-2" style={{ borderBlockStart: "1px solid var(--stage-border)" }}>
        <div className="flex flex-wrap items-center justify-between gap-2 text-[13px]">
          <span className="font-medium" style={{ color: "var(--stage-text)" }}>
            {flaggedFrames.length > 0
              ? `Flagged frames (${flaggedFrames.length} above 55%)`
              : `Sampled keyframes (${keyframes.length})`}
          </span>
          <span className="vl-tabular text-[12px]" style={{ color: "var(--stage-muted)" }}>
            Face detected in {temporal.faces_detected_frames} of {temporal.frames_sampled} sampled frames
          </span>
        </div>

        {keyframes.length > 0 && (
          <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-3 md:grid-cols-6">
            {keyframes.map((kf) => {
              const idx = frames.findIndex((f) => f.frame_index === kf.frame_index);
              const pct = kf.fake_probability * 100;
              const isSelected = idx === selectedIdx;
              return (
                <button
                  key={kf.frame_index}
                  type="button"
                  onClick={() => jumpToFrame(idx, kf.timestamp_sec)}
                  className="overflow-hidden rounded-[6px] border p-0 text-start cursor-pointer"
                  style={{
                    background: "transparent",
                    borderColor: isSelected ? "var(--stage-text)" : "var(--stage-border)",
                  }}
                >
                  <img
                    src={kf.keyframe_artifact!}
                    alt={`Frame at ${kf.timestamp_sec.toFixed(1)}s`}
                    className="block aspect-video w-full object-cover"
                  />
                  <div className="flex items-center justify-between px-2 py-1 text-[12px] vl-tabular">
                    <span style={{ color: "var(--stage-text)" }}>{kf.timestamp_sec.toFixed(1)}s</span>
                    <span
                      style={{
                        color:
                          pct >= 55 ? "var(--fake)" : pct >= 35 ? "var(--uncertain)" : "var(--real)",
                      }}
                    >
                      {pct.toFixed(0)}%
                    </span>
                  </div>
                </button>
              );
            })}
          </div>
        )}

        {/* Compact face track strip */}
        <div className="flex flex-wrap gap-1.5 pt-2" aria-label="Face detection track across sampled frames">
          {frames.map((fr, idx) => (
            <button
              key={fr.frame_index}
              type="button"
              onClick={() => jumpToFrame(idx, fr.timestamp_sec)}
              title={`${fr.timestamp_sec.toFixed(1)}s — ${fr.face_count} face(s), ${(fr.fake_probability * 100).toFixed(0)}% risk`}
              aria-label={`Jump to ${fr.timestamp_sec.toFixed(1)} seconds, ${fr.face_count} face detected`}
              className="rounded-[4px] border px-2 py-0.5 text-[11px] vl-tabular cursor-pointer"
              style={{
                background: idx === selectedIdx ? "var(--stage-text)" : "transparent",
                color: idx === selectedIdx ? "var(--stage)" : "var(--stage-muted)",
                borderColor: fr.face_detected ? "var(--accent)" : "var(--stage-border)",
              }}
            >
              {fr.timestamp_sec.toFixed(1)}s · {fr.face_count}f
            </button>
          ))}
        </div>
      </div>

      <p className="text-[13px]" style={{ color: "var(--stage-muted)" }}>
        Video timeline samples frames evenly across the clip and scores isolated face crops. Limit: fast cuts between sampled frames or heavy motion blur can hide localized edits.
      </p>
    </section>
  );
}
