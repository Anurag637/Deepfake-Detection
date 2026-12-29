export interface SkeletonProps {
  width?: string;
  height?: string;
  className?: string;
}

export function Skeleton({ width = "100%", height = "16px", className = "" }: SkeletonProps) {
  return (
    <span
      className={`vl-skeleton ${className}`.trim()}
      style={{ inlineSize: width, blockSize: height }}
      aria-hidden="true"
    />
  );
}
