import { useId, useRef, useState } from "react";
import { UploadCloud, X } from "lucide-react";
import { formatBytes } from "../lib/format";

interface DropzoneProps {
  accept: string;
  multiple?: boolean;
  label: string;
  hint: string;
  files: File[];
  disabled?: boolean;
  onFilesSelected: (files: File[]) => void;
  onClear?: () => void;
}

export function Dropzone({
  accept,
  multiple = false,
  label,
  hint,
  files,
  disabled = false,
  onFilesSelected,
  onClear,
}: DropzoneProps) {
  const inputId = useId();
  const inputRef = useRef<HTMLInputElement>(null);
  const [dragging, setDragging] = useState(false);

  const handleFiles = (list: FileList | null) => {
    if (!list || list.length === 0) return;
    const arr = Array.from(list);
    onFilesSelected(multiple ? arr.slice(0, 12) : [arr[0]]);
  };

  return (
    <div
      className="rounded-xl border-2 border-dashed p-5 transition-colors"
      style={{
        borderColor: dragging ? "var(--accent)" : "var(--border-strong)",
        background: dragging ? "var(--accent-soft)" : "var(--bg-subtle)",
        opacity: disabled ? 0.6 : 1,
      }}
      onDragOver={(e) => {
        e.preventDefault();
        if (!disabled) setDragging(true);
      }}
      onDragLeave={() => setDragging(false)}
      onDrop={(e) => {
        e.preventDefault();
        setDragging(false);
        if (!disabled) handleFiles(e.dataTransfer.files);
      }}
    >
      <input
        ref={inputRef}
        id={inputId}
        type="file"
        accept={accept}
        multiple={multiple}
        disabled={disabled}
        className="visually-hidden"
        onChange={(e) => {
          handleFiles(e.target.files);
          e.target.value = "";
        }}
      />

      <div className="flex flex-col items-center justify-center gap-2.5 text-center sm:flex-row sm:justify-between sm:text-start">
        <div className="flex flex-col items-center gap-2.5 sm:flex-row">
          <span
            className="flex h-11 w-11 shrink-0 items-center justify-center rounded-xl"
            style={{ background: "var(--accent-soft)", color: "var(--accent)" }}
            aria-hidden="true"
          >
            <UploadCloud size={22} />
          </span>
          <div>
            <p className="text-sm font-semibold" style={{ color: "var(--text-primary)" }}>
              {label}
            </p>
            <p className="text-xs" style={{ color: "var(--text-muted)" }}>
              {hint}
            </p>
          </div>
        </div>
        <div className="flex items-center gap-2">
          <label
            htmlFor={inputId}
            className="btn-ghost cursor-pointer"
            aria-disabled={disabled}
          >
            Browse {multiple ? "files" : "file"}
          </label>
          {files.length > 0 && onClear && (
            <button
              type="button"
              onClick={onClear}
              className="btn-ghost"
              aria-label="Clear selected files"
              disabled={disabled}
            >
              <X size={15} />
            </button>
          )}
        </div>
      </div>

      {files.length > 0 && (
        <ul className="mt-4 flex flex-wrap gap-2" aria-label="Selected files">
          {files.map((f, i) => (
            <li
              key={`${f.name}-${i}`}
              className="inline-flex max-w-full items-center gap-2 rounded-lg border px-2.5 py-1 text-xs"
              style={{
                borderColor: "var(--border-subtle)",
                background: "var(--bg-surface)",
              }}
            >
              <span className="truncate font-medium" style={{ maxInlineSize: "16rem" }}>
                {f.name}
              </span>
              <span className="shrink-0 font-mono" style={{ color: "var(--text-muted)" }}>
                {formatBytes(f.size)}
              </span>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
