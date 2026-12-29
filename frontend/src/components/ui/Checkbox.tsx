import { type InputHTMLAttributes, type ReactNode, useId } from "react";

export interface CheckboxProps extends Omit<InputHTMLAttributes<HTMLInputElement>, "type"> {
  label: ReactNode;
  description?: string;
}

export function Checkbox({ label, description, id, className = "", ...rest }: CheckboxProps) {
  const generatedId = useId();
  const fieldId = id ?? generatedId;

  return (
    <label htmlFor={fieldId} className={`vl-check-row items-start ${className}`.trim()}>
      <input id={fieldId} type="checkbox" className="vl-checkbox mt-0.5" {...rest} />
      <span className="min-w-0">
        <span className="block">{label}</span>
        {description && (
          <span className="block text-[13px] vl-muted">{description}</span>
        )}
      </span>
    </label>
  );
}
