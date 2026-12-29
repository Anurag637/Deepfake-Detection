import { ShieldCheck } from "lucide-react";

export function BrandMark({ collapsed = false }: { collapsed?: boolean }) {
  return (
    <span className="inline-flex items-center gap-2">
      <span
        className="inline-flex h-7 w-7 shrink-0 items-center justify-center rounded-[6px]"
        style={{ background: "var(--accent)", color: "var(--accent-contrast)" }}
        aria-hidden="true"
      >
        <ShieldCheck size={16} />
      </span>
      {!collapsed && (
        <span className="text-[15px] font-semibold tracking-tight" style={{ color: "var(--text)" }}>
          VeriLens AI
        </span>
      )}
    </span>
  );
}
