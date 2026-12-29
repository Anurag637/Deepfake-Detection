import { useRef, useState } from "react";
import { MoveHorizontal } from "lucide-react";

export interface BeforeAfterSliderProps {
  beforeSrc: string;
  beforeAlt: string;
  beforeLabel: string;
  afterSrc: string;
  afterAlt: string;
  afterLabel: string;
  initialPosition?: number;
  maxHeight?: string;
}

export function BeforeAfterSlider({
  beforeSrc,
  beforeAlt,
  beforeLabel,
  afterSrc,
  afterAlt,
  afterLabel,
  initialPosition = 50,
  maxHeight = "480px",
}: BeforeAfterSliderProps) {
  const [pos, setPos] = useState(initialPosition);
  const boxRef = useRef<HTMLDivElement>(null);

  const updateFromClientX = (clientX: number) => {
    const rect = boxRef.current?.getBoundingClientRect();
    if (!rect || rect.width <= 0) return;
    const pct = ((clientX - rect.left) / rect.width) * 100;
    setPos(Math.round(Math.max(0, Math.min(100, pct))));
  };

  return (
    <div className="space-y-2">
      <div
        ref={boxRef}
        className="relative overflow-hidden select-none rounded-[6px]"
        style={{ background: "var(--stage)", maxBlockSize: maxHeight }}
        onPointerMove={(e) => {
          if (e.buttons === 1) updateFromClientX(e.clientX);
        }}
        onPointerDown={(e) => {
          if ((e.target as HTMLElement).tagName === "INPUT") return;
          updateFromClientX(e.clientX);
        }}
      >
        <img
          src={afterSrc}
          alt={afterAlt}
          draggable={false}
          className="block w-full object-contain"
          style={{ maxBlockSize: maxHeight }}
        />

        <div
          className="pointer-events-none absolute inset-0 overflow-hidden"
          style={{ clipPath: `inset(0 ${100 - pos}% 0 0)` }}
        >
          <img
            src={beforeSrc}
            alt={beforeAlt}
            draggable={false}
            className="block h-full w-full object-contain"
            style={{ maxBlockSize: maxHeight }}
          />
        </div>

        {/* Vertical hairline divider (flat, no glow) */}
        <div
          className="pointer-events-none absolute inset-y-0 w-px"
          style={{ left: `${pos}%`, background: "var(--stage-text)" }}
          aria-hidden="true"
        >
          <span
            className="absolute top-1/2 flex h-7 w-7 -translate-x-1/2 -translate-y-1/2 items-center justify-center rounded-[6px] border"
            style={{
              background: "var(--stage)",
              borderColor: "var(--stage-text)",
              color: "var(--stage-text)",
            }}
          >
            <MoveHorizontal size={14} />
          </span>
        </div>

        <span
          className="pointer-events-none absolute top-3 left-3 rounded-[6px] border px-2 py-0.5 text-[12px] font-medium"
          style={{
            background: "var(--stage)",
            borderColor: "var(--stage-border)",
            color: "var(--stage-text)",
          }}
        >
          {beforeLabel}
        </span>
        <span
          className="pointer-events-none absolute top-3 right-3 rounded-[6px] border px-2 py-0.5 text-[12px] font-medium"
          style={{
            background: "var(--stage)",
            borderColor: "var(--stage-border)",
            color: "var(--stage-text)",
          }}
        >
          {afterLabel}
        </span>

        {/* Keyboard-accessible range control spanning frame */}
        <label className="visually-hidden" htmlFor="vl-compare-range">
          Compare {beforeLabel} and {afterLabel} position
        </label>
        <input
          id="vl-compare-range"
          type="range"
          min={0}
          max={100}
          value={pos}
          onChange={(e) => setPos(Number(e.target.value))}
          aria-label={`Reveal ${beforeLabel} vs ${afterLabel}`}
          className="absolute inset-0 h-full w-full cursor-ew-resize opacity-0"
        />
      </div>
      <div className="flex items-center justify-between gap-2 text-[12px]" style={{ color: "var(--stage-muted)" }}>
        <span>Drag across the image or use Left and Right arrow keys</span>
        <span className="vl-tabular">{pos}%</span>
      </div>
    </div>
  );
}
