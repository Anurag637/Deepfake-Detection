import { type ReactNode, useEffect, useId, useRef } from "react";
import { X } from "lucide-react";
import { Button } from "./Button";

export interface ModalProps {
  open: boolean;
  title: string;
  description?: string;
  onClose: () => void;
  footer?: ReactNode;
  children?: ReactNode;
  maxWidth?: string;
}

export function Modal({
  open,
  title,
  description,
  onClose,
  footer,
  children,
  maxWidth,
}: ModalProps) {
  const ref = useRef<HTMLDialogElement>(null);
  const titleId = useId();
  const descId = useId();

  useEffect(() => {
    const dialog = ref.current;
    if (!dialog) return;
    if (open && !dialog.open) dialog.showModal();
    else if (!open && dialog.open) dialog.close();
  }, [open]);

  // Fallback light-dismiss for browsers lacking HTMLDialogElement.closedBy
  useEffect(() => {
    const dialog = ref.current;
    if (!dialog || "closedBy" in HTMLDialogElement.prototype) return;
    let downOutside = false;
    const outside = (e: PointerEvent) => {
      const r = dialog.getBoundingClientRect();
      return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
    };
    const onDown = (e: PointerEvent) => {
      downOutside = outside(e);
    };
    const onUp = (e: PointerEvent) => {
      if (downOutside && outside(e)) dialog.close();
    };
    dialog.addEventListener("pointerdown", onDown);
    dialog.addEventListener("pointerup", onUp);
    return () => {
      dialog.removeEventListener("pointerdown", onDown);
      dialog.removeEventListener("pointerup", onUp);
    };
  }, []);

  return (
    <dialog
      ref={ref}
      className="vl-dialog"
      style={maxWidth ? { maxInlineSize: maxWidth } : undefined}
      aria-labelledby={titleId}
      aria-describedby={description ? descId : undefined}
      {...({ closedby: "any" } as Record<string, string>)}
      onClose={onClose}
    >
      <div className="p-6 space-y-4">
        <div className="flex items-start justify-between gap-4">
          <div className="min-w-0 space-y-1">
            <h2 id={titleId} className="text-[18px] font-semibold">
              {title}
            </h2>
            {description && (
              <p id={descId} className="text-[14px] vl-muted">
                {description}
              </p>
            )}
          </div>
          <Button variant="quiet" iconOnly aria-label="Close dialog" onClick={() => ref.current?.close()}>
            <X size={16} aria-hidden="true" />
          </Button>
        </div>
        {children && <div>{children}</div>}
        {footer && (
          <div
            className="flex flex-wrap justify-end gap-2 pt-4"
            style={{ borderBlockStart: "1px solid var(--border)" }}
          >
            {footer}
          </div>
        )}
      </div>
    </dialog>
  );
}
