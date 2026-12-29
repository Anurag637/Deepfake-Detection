import { useEffect, useRef } from "react";
import { AlertTriangle } from "lucide-react";

interface ConfirmDialogProps {
  open: boolean;
  title: string;
  description: string;
  confirmLabel?: string;
  destructive?: boolean;
  onConfirm: () => void;
  onClose: () => void;
}

export function ConfirmDialog({
  open,
  title,
  description,
  confirmLabel = "Confirm",
  destructive = true,
  onConfirm,
  onClose,
}: ConfirmDialogProps) {
  const ref = useRef<HTMLDialogElement>(null);

  useEffect(() => {
    const dialog = ref.current;
    if (!dialog) return;
    if (open && !dialog.open) {
      dialog.showModal();
    } else if (!open && dialog.open) {
      dialog.close();
    }
  }, [open]);

  // Fallback light-dismiss for browsers missing HTMLDialogElement.closedBy
  useEffect(() => {
    const dialog = ref.current;
    if (!dialog || "closedBy" in HTMLDialogElement.prototype) return;
    let pressedOutside = false;
    const isOutside = (e: PointerEvent) => {
      const r = dialog.getBoundingClientRect();
      return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
    };
    const onDown = (e: PointerEvent) => {
      pressedOutside = isOutside(e);
    };
    const onUp = (e: PointerEvent) => {
      if (pressedOutside && isOutside(e)) dialog.close();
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
      aria-labelledby="confirm-dialog-title"
      {...({ closedby: "any" } as Record<string, string>)}
      onClose={() => {
        const dialog = ref.current;
        if (dialog) {
          const action = dialog.returnValue;
          dialog.returnValue = "";
          if (action === "confirm") {
            onConfirm();
          }
        }
        onClose();
      }}
    >
      <div className="p-6">
        <div className="flex items-start gap-3">
          {destructive && (
            <span
              className="mt-0.5 flex h-9 w-9 shrink-0 items-center justify-center rounded-lg"
              style={{
                background: "var(--tone-danger-soft)",
                color: "var(--tone-danger)",
              }}
              aria-hidden="true"
            >
              <AlertTriangle size={18} />
            </span>
          )}
          <div className="min-w-0">
            <h1 id="confirm-dialog-title" className="text-lg font-semibold">
              {title}
            </h1>
            <p className="mt-1.5 text-sm leading-relaxed" style={{ color: "var(--text-secondary)" }}>
              {description}
            </p>
          </div>
        </div>
        <form method="dialog" className="mt-6 flex justify-end gap-2.5">
          <button type="submit" value="cancel" className="btn-ghost" autoFocus>
            Cancel
          </button>
          <button
            type="submit"
            value="confirm"
            className={destructive ? "btn-danger" : "btn-primary"}
          >
            {confirmLabel}
          </button>
        </form>
      </div>
    </dialog>
  );
}
