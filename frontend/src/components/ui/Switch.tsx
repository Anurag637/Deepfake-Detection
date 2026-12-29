import { type InputHTMLAttributes, type ReactNode, useId } from "react";

export interface SwitchProps extends Omit<InputHTMLAttributes<HTMLInputElement>, "type"> {
  label: ReactNode;
  description?: string;
}

export function Switch({ label, description, id, className = "", ...rest }: SwitchProps) {
  const generatedId = useId();
  const fieldId = id ?? generatedId;

  return (
    <label htmlFor={fieldId} className={`vl-check-row justify-between gap-4 ${className}`.trim()}>
      <span className="min-w-0">
        <span className="block">{label}</span>
        {description && (
          <span className="block text-[13px] vl-muted">{description}</span>
        )}
      </span>
      <span className="relative inline-flex items-center">
        <input
          id={fieldId}
          type="checkbox"
          role="switch"
          className="vl-switch-input"
          {...rest}
        />
        <span className="vl-switch-track" aria-hidden="true">
          <span className="vl-switch-thumb" />
        </span>
      </span>
    </label>
  );
}
