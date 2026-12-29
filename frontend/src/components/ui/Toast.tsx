import {
  type ReactNode,
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { AlertCircle, CheckCircle2, Info, X } from "lucide-react";

export type ToastTone = "neutral" | "real" | "fake" | "uncertain";

interface ToastItem {
  id: number;
  message: string;
  tone: ToastTone;
}

interface ToastContextValue {
  toast: (message: string, tone?: ToastTone) => void;
}

const ToastContext = createContext<ToastContextValue | null>(null);

export function ToastProvider({ children }: { children: ReactNode }) {
  const [items, setItems] = useState<ToastItem[]>([]);
  const [announce, setAnnounce] = useState("");
  const nextId = useRef(1);
  const lastMsg = useRef("");

  const dismiss = useCallback((id: number) => {
    setItems((prev) => prev.filter((item) => item.id !== id));
  }, []);

  const toast = useCallback((message: string, tone: ToastTone = "neutral") => {
    const id = nextId.current++;
    setItems((prev) => [...prev.slice(-3), { id, message, tone }]);
    const deduped = message === lastMsg.current ? `${message}\u00A0` : message;
    lastMsg.current = deduped;
    setAnnounce(deduped);
  }, []);

  useEffect(() => {
    if (items.length === 0) return;
    const latest = items[0];
    const timer = window.setTimeout(() => dismiss(latest.id), 6000);
    return () => window.clearTimeout(timer);
  }, [items, dismiss]);

  const value = useMemo(() => ({ toast }), [toast]);

  return (
    <ToastContext.Provider value={value}>
      {children}
      <div className="visually-hidden" aria-live="polite" aria-atomic="true">
        {announce}
      </div>
      <div className="vl-toast-region" role="region" aria-label="Notifications">
        {items.map((item) => {
          const Icon =
            item.tone === "real"
              ? CheckCircle2
              : item.tone === "fake" || item.tone === "uncertain"
                ? AlertCircle
                : Info;
          const color =
            item.tone === "real"
              ? "var(--real)"
              : item.tone === "fake"
                ? "var(--fake)"
                : item.tone === "uncertain"
                  ? "var(--uncertain)"
                  : "var(--accent)";
          return (
            <div key={item.id} className="vl-toast" data-tone={item.tone}>
              <Icon size={16} className="mt-0.5 shrink-0" style={{ color }} aria-hidden="true" />
              <span className="flex-1 text-[14px]">{item.message}</span>
              <button
                type="button"
                className="vl-btn vl-btn-quiet vl-btn-icon"
                style={{ minInlineSize: "24px", minBlockSize: "24px" }}
                aria-label="Dismiss notification"
                onClick={() => dismiss(item.id)}
              >
                <X size={14} aria-hidden="true" />
              </button>
            </div>
          );
        })}
      </div>
    </ToastContext.Provider>
  );
}

export function useToast(): ToastContextValue {
  const ctx = useContext(ToastContext);
  if (!ctx) throw new Error("useToast must be used inside ToastProvider");
  return ctx;
}
