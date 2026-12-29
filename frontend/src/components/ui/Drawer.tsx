import { type ReactNode, useEffect, useId, useRef } from "react";
import { X } from "lucide-react";
import { Button } from "./Button";

export interface DrawerProps {
  open: boolean;
  title: string;
  side?: "left" | "right";
  onClose: () => void;
  children: ReactNode;
}

export function Drawer({ open, title, side = "left", onClose, children }: DrawerProps) {
  const ref = useRef<HTMLDialogElement>(null);
  const titleId = useId();

  useEffect(() => {
    const dialog = ref.current;
    if (!dialog) return;
    if (open && !dialog.open) dialog.showModal();
    else if (!open && dialog.open) dialog.close();
  }, [open]);

  // Backdrop click light-dismiss
  useEffect(() => {
    const dialog = ref.current;
    if (!dialog || "closedBy" in HTMLDialogElement.prototype) return;
    const onClick = (e: MouseEvent) => {
      if (e.target === dialog) dialog.close();
    };
    dialog.addEventListener("click", onClick);
    return () => dialog.removeEventListener("click", onClick);
  }, []);

  return (
    <dialog
      ref={ref}
      className="vl-drawer"
      data-side={side}
      aria-labelledby={titleId}
      {...({ closedby: "any" } as Record<string, string>)}
      onClose={onClose}
    >
      <div className="flex h-full flex-col">
        <div
          className="flex items-center justify-between px-4"
          style={{ blockSize: "var(--topbar-height)", borderBlockEnd: "1px solid var(--border)" }}
        >
          <h2 id={titleId} className="text-[15px] font-semibold">
            {title}
          </h2>
          <Button
            variant="quiet"
            iconOnly
            aria-label="Close panel"
            autoFocus
            onClick={() => ref.current?.close()}
          >
            <X size={16} aria-hidden="true" />
          </Button>
        </div>
        <div className="flex-1 overflow-y-auto">{children}</div>
      </div>
    </dialog>
  );
}
