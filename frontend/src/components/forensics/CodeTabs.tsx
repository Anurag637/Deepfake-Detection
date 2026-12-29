import { useState } from "react";
import { Check, Copy } from "lucide-react";
import { Button, Tabs } from "../ui";

export interface CodeTabsProps {
  snippets: {
    curl: string;
    python: string;
    js: string;
  };
  title?: string;
}

export function CodeTabs({ snippets, title }: CodeTabsProps) {
  const [lang, setLang] = useState<"curl" | "python" | "js">("curl");
  const [copied, setCopied] = useState(false);

  const copy = async () => {
    try {
      await navigator.clipboard.writeText(snippets[lang]);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 2000);
    } catch {
      // clipboard unavailable
    }
  };

  return (
    <div className="vl-panel overflow-hidden">
      <div
        className="flex flex-wrap items-center justify-between gap-2 px-3 pt-1"
        style={{ borderBlockEnd: "1px solid var(--border)" }}
      >
        <div className="flex items-center gap-3">
          {title && <span className="px-1 text-[13px] font-medium vl-muted">{title}</span>}
          <Tabs
            label="Code language"
            value={lang}
            onChange={(id) => setLang(id as "curl" | "python" | "js")}
            items={[
              { id: "curl", label: "curl" },
              { id: "python", label: "Python" },
              { id: "js", label: "JavaScript" },
            ]}
            className="border-b-0"
          />
        </div>
        <Button variant="quiet" size="sm" onClick={copy} aria-label={`Copy ${lang} code`}>
          {copied ? <Check size={14} aria-hidden="true" /> : <Copy size={14} aria-hidden="true" />}
          <span>{copied ? "Copied" : "Copy"}</span>
        </Button>
      </div>
      <pre
        className="vl-mono m-0 overflow-x-auto p-4 text-[13px] leading-relaxed"
        style={{ background: "var(--stage)", color: "var(--stage-text)" }}
      >
        <code>{snippets[lang]}</code>
      </pre>
    </div>
  );
}
