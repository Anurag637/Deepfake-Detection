import { type KeyboardEvent, type ReactNode, useId } from "react";

export interface TabItem {
  id: string;
  label: ReactNode;
  disabled?: boolean;
}

export interface TabsProps {
  label: string;
  items: TabItem[];
  value: string;
  onChange: (id: string) => void;
  className?: string;
}

export function Tabs({ label, items, value, onChange, className = "" }: TabsProps) {
  const groupId = useId();

  const onKeyDown = (e: KeyboardEvent<HTMLButtonElement>, idx: number) => {
    const enabled = items.map((item, i) => ({ item, i })).filter((x) => !x.item.disabled);
    if (enabled.length === 0) return;
    const pos = enabled.findIndex((x) => x.i === idx);
    let nextIdx: number | null = null;
    if (e.key === "ArrowRight") nextIdx = enabled[(pos + 1) % enabled.length].i;
    else if (e.key === "ArrowLeft") nextIdx = enabled[(pos - 1 + enabled.length) % enabled.length].i;
    else if (e.key === "Home") nextIdx = enabled[0].i;
    else if (e.key === "End") nextIdx = enabled[enabled.length - 1].i;
    if (nextIdx !== null) {
      e.preventDefault();
      onChange(items[nextIdx].id);
      const target = document.getElementById(`${groupId}-tab-${items[nextIdx].id}`);
      target?.focus();
    }
  };

  return (
    <div role="tablist" aria-label={label} className={`vl-tablist ${className}`.trim()}>
      {items.map((item, idx) => {
        const selected = item.id === value;
        return (
          <button
            key={item.id}
            id={`${groupId}-tab-${item.id}`}
            type="button"
            role="tab"
            aria-selected={selected}
            disabled={item.disabled}
            tabIndex={selected ? 0 : -1}
            className="vl-tab"
            onClick={() => onChange(item.id)}
            onKeyDown={(e) => onKeyDown(e, idx)}
          >
            {item.label}
          </button>
        );
      })}
    </div>
  );
}
