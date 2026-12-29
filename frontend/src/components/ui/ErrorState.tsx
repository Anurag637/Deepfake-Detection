import type { ReactNode } from "react";
import { AlertCircle } from "lucide-react";
import { Button } from "./Button";

export interface ErrorStateProps {
  title?: string;
  message: string;
  onRetry?: () => void;
  action?: ReactNode;
}

export function ErrorState({
  title = "Something went wrong",
  message,
  onRetry,
  action,
}: ErrorStateProps) {
  return (
    <div
      role="alert"
      className="flex flex-col gap-3 rounded-[6px] border px-4 py-4 sm:flex-row sm:items-start sm:justify-between"
      style={{ borderColor: "var(--fake)", background: "var(--fake-tint)" }}
    >
      <div className="flex items-start gap-2.5 min-w-0">
        <AlertCircle
          size={18}
          className="mt-0.5 shrink-0"
          style={{ color: "var(--fake)" }}
          aria-hidden="true"
        />
        <div className="min-w-0 space-y-0.5">
          <p className="text-[14px] font-semibold" style={{ color: "var(--text)" }}>
            {title}
          </p>
          <p className="text-[14px]" style={{ color: "var(--text)" }}>
            {message}
          </p>
        </div>
      </div>
      {(onRetry || action) && (
        <div className="flex shrink-0 items-center gap-2">
          {onRetry && (
            <Button variant="secondary" size="sm" onClick={onRetry}>
              Retry
            </Button>
          )}
          {action}
        </div>
      )}
    </div>
  );
}
