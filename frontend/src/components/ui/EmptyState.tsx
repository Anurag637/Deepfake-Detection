import type { ReactNode } from "react";

export interface EmptyStateProps {
  icon?: ReactNode;
  title: string;
  description: string;
  action?: ReactNode;
}

export function EmptyState({ icon, title, description, action }: EmptyStateProps) {
  return (
    <div className="flex flex-col items-center justify-center gap-3 px-6 py-12 text-center">
      {icon && (
        <span className="vl-muted" aria-hidden="true">
          {icon}
        </span>
      )}
      <h2 className="text-[17px] font-semibold">{title}</h2>
      <p className="max-w-md text-[14px] vl-muted">{description}</p>
      {action && <div className="mt-2">{action}</div>}
    </div>
  );
}
