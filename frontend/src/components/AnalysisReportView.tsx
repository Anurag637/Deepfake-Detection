import type { AnalysisResponse } from "../types/api";
import { AudioForensicsView } from "./AudioForensicsView";
import { ForensicsMetadata } from "./ForensicsMetadata";
import { MediaCompare } from "./MediaCompare";
import { VerdictGauge } from "./VerdictGauge";
import { VideoTimeline } from "./VideoTimeline";

export function AnalysisReportView({ analysis }: { analysis: AnalysisResponse }) {
  return (
    <div className="space-y-5">
      <VerdictGauge analysis={analysis} />
      {analysis.temporal && <VideoTimeline temporal={analysis.temporal} />}
      {analysis.artifacts.original && <MediaCompare analysis={analysis} />}
      {analysis.audio_forensics && <AudioForensicsView audio={analysis.audio_forensics} />}
      <ForensicsMetadata analysis={analysis} />
    </div>
  );
}
