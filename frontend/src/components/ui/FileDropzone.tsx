import { type ReactNode, useId, useState } from "react";
import { Upload, X } from "lucide-react";
import { formatBytes } from "../../lib/format";
import { Button } from "./Button";

export interface FileDropzoneProps {
  accept: string;
  label: string;
  hint: string;
  multiple?: boolean;
  files: File[];
  disabled?: boolean;
  preview?: ReactNode;
  onFilesSelected: (files: File[]) => void;
  onClear?: () => void;
}

export function FileDropzone({
  accept,
  label,
  hint,
  multiple = false,
  files,
  disabled = false,
  preview,
  onFilesSelected,
  onClear,
}: FileDropzoneProps) {
  const id = useId();
  const [dragging, setDragging] = useState(false);

  const pick = (list: FileList | null) => {
    if (!list || list.length === 0) return;
    const arr = Array.from(list);
    onFilesSelected(multiple ? arr.slice(0, 12) : [arr[0]]);
  };

  return (
    <div
      className="rounded-[6px] border border-dashed p-6 transition-colors"
      style={{
        borderColor: dragging ? "var(--accent)" : "var(--border)",
        background: dragging ? "var(--accent-tint)" : "var(--surface)",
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
        if (!disabled) pick(e.dataTransfer.files);
      }}
    >
      <input
        id={id}
        type="file"
        accept={accept}
        multiple={multiple}
        disabled={disabled}
        className="visually-hidden"
        onChange={(e) => {
          pick(e.target.files);
          e.target.value = "";
        }}
      />

      {files.length === 0 ? (
        <div className="flex flex-col items-center gap-3 py-6 text-center">
          <Upload size={24} className="vl-muted" aria-hidden="true" />
          <div className="space-y-1">
            <p className="text-[15px] font-medium">{label}</p>
            <p className="text-[13px] vl-muted">{hint}</p>
          </div>
          <label
            htmlFor={id}
            className={`vl-btn vl-btn-secondary mt-1 ${disabled ? "pointer-events-none opacity-50" : ""}`}
          >
            Choose {multiple ? "files" : "file"}
          </label>
        </div>
      ) : (
        <div className="space-y-4">
          {preview}
          <div className="flex flex-wrap items-center justify-between gap-3">
            <ul className="flex flex-wrap gap-2 list-none p-0 m-0" aria-label="Selected files">
              {files.map((f, idx) => (
                <li
                  key={`${f.name}-${idx}`}
                  className="inline-flex max-w-full items-center gap-2 rounded-[6px] border px-2.5 py-1 text-[13px]"
                  style={{ borderColor: "var(--border)", background: "var(--bg)" }}
                >
                  <span className="truncate font-medium" style={{ maxInlineSize: "240px" }}>
                    {f.name}
                  </span>
                  <span className="vl-tabular shrink-0 vl-muted">{formatBytes(f.size)}</span>
                </li>
              ))}
            </ul>
            <div className="flex items-center gap-2">
              <label htmlFor={id} className="vl-btn vl-btn-secondary vl-btn-sm">
                Replace
              </label>
              {onClear && (
                <Button variant="quiet" size="sm" onClick={onClear} disabled={disabled} aria-label="Clear selected files">
                  <X size={14} aria-hidden="true" />
                  Clear
                </Button>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
