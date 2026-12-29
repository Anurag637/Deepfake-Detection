import { type ReactNode, useEffect, useId, useRef, useState } from "react";
import { HelpCircle } from "lucide-react";

export interface TooltipProps {
  content: string;
  label?: string;
  children?: ReactNode;
}

/**
 * Accessible tooltip / toggletip: opens on hover, focus, or click,
 * dismisses on Escape or outside click, never steals focus (WCAG 1.4.13).
 */
export function Tooltip({ content, label = "More information", children }: TooltipProps) {
  const [open, setOpen] = useState(false);
  const [pos, setPos] = useState<{ top: number; left: number }>({ top: 0, left: 0 });
  const triggerRef = useRef<HTMLButtonElement>(null);
  const id = useId();

  const updatePos = () => {
    const el = triggerRef.current;
    if (!el) return;
    const r = el.getBoundingClientRect();
    const width = 260;
    const left = Math.max(12, Math.min(window.innerWidth - width - 12, r.left + r.width / 2 - width / 2));
    const top = r.top > 96 ? r.top - 8 : r.bottom + 8;
    setPos({ top, left });
  };

  useEffect(() => {
    if (!open) return;
    updatePos();
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setOpen(false);
    };
    const onScroll = () => setOpen(false);
    window.addEventListener("keydown", onKey);
    window.addEventListener("scroll", onScroll, { passive: true, capture: true });
    return () => {
      window.removeEventListener("keydown", onKey);
      window.removeEventListener("scroll", onScroll, true);
    };
  }, [open]);

  return (
    <span className="vl-tooltip-wrap">
      <button
        ref={triggerRef}
        type="button"
        aria-label={children ? undefined : label}
        aria-describedby={open ? id : undefined}
        aria-expanded={open}
        onMouseEnter={() => {
          updatePos();
          setOpen(true);
        }}
        onMouseLeave={() => setOpen(false)}
        onFocus={() => {
          updatePos();
          setOpen(true);
        }}
        onBlur={() => setOpen(false)}
        onClick={() => setOpen((v) => !v)}
        className="inline-flex items-center justify-center rounded-[6px] border-0 bg-transparent p-1 vl-muted cursor-pointer"
        style={{ color: "var(--muted)" }}
      >
        {children ?? <HelpCircle size={14} aria-hidden="true" />}
      </button>
      {open && (
        <span
          id={id}
          role="tooltip"
          className="vl-tooltip-bubble"
          style={{
            top: pos.top,
            left: pos.left,
            transform: triggerRef.current && triggerRef.current.getBoundingClientRect().top > 96 ? "translateY(-100%)" : undefined,
          }}
        >
          {content}
        </span>
      )}
    </span>
  );
}
