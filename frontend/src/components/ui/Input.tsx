import { type InputHTMLAttributes, type ReactNode, type TextareaHTMLAttributes, useId } from "react";

export interface InputProps extends InputHTMLAttributes<HTMLInputElement> {
  label?: string;
  hint?: string;
  error?: string;
  trailing?: ReactNode;
}

export function Input({
  label,
  hint,
  error,
  trailing,
  id,
  className = "",
  ...rest
}: InputProps) {
  const generatedId = useId();
  const fieldId = id ?? generatedId;
  const hintId = hint ? `${fieldId}-hint` : undefined;
  const errId = error ? `${fieldId}-error` : undefined;
  const describedBy = [errId, hintId].filter(Boolean).join(" ") || undefined;

  return (
    <div className="vl-field">
      {label && (
        <label htmlFor={fieldId} className="vl-label">
          {label}
        </label>
      )}
      <div className="relative">
        <input
          id={fieldId}
          aria-invalid={error ? true : undefined}
          aria-describedby={describedBy}
          className={`vl-input ${trailing ? "pr-11" : ""} ${className}`.trim()}
          {...rest}
        />
        {trailing && (
          <div className="absolute inset-y-0 right-1 flex items-center">{trailing}</div>
        )}
      </div>
      {error && (
        <span id={errId} role="alert" className="vl-field-error">
          {error}
        </span>
      )}
      {hint && !error && (
        <span id={hintId} className="vl-hint">
          {hint}
        </span>
      )}
    </div>
  );
}

export interface TextareaProps extends TextareaHTMLAttributes<HTMLTextAreaElement> {
  label?: string;
  hint?: string;
  error?: string;
}

export function Textarea({
  label,
  hint,
  error,
  id,
  className = "",
  ...rest
}: TextareaProps) {
  const generatedId = useId();
  const fieldId = id ?? generatedId;
  const hintId = hint ? `${fieldId}-hint` : undefined;
  const errId = error ? `${fieldId}-error` : undefined;
  const describedBy = [errId, hintId].filter(Boolean).join(" ") || undefined;

  return (
    <div className="vl-field">
      {label && (
        <label htmlFor={fieldId} className="vl-label">
          {label}
        </label>
      )}
      <textarea
        id={fieldId}
        aria-invalid={error ? true : undefined}
        aria-describedby={describedBy}
        className={`vl-textarea ${className}`.trim()}
        {...rest}
      />
      {error && (
        <span id={errId} role="alert" className="vl-field-error">
          {error}
        </span>
      )}
      {hint && !error && (
        <span id={hintId} className="vl-hint">
          {hint}
        </span>
      )}
    </div>
  );
}
