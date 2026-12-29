import { type ReactNode, useState } from "react";
import { Menu, Moon, Sun } from "lucide-react";
import { IS_HF_SPACE_MODE } from "../../lib/api";
import { BACKEND_DEFAULTS } from "../../lib/constants";
import { Link, useRouter } from "../../lib/router";
import { useTheme } from "../../lib/theme";
import type { UserProfile } from "../../types/api";
import { Button, Drawer } from "../ui";
import { BrandMark } from "./BrandMark";

const PUBLIC_LINKS = [
  { to: "/how-it-works", label: "How it works" },
  { to: "/models", label: "Models" },
  { to: "/pricing", label: "Pricing" },
  { to: "/api-docs", label: "API docs" },
];

export function PublicLayout({
  user,
  children,
}: {
  user: UserProfile | null;
  children: ReactNode;
}) {
  const { pathname } = useRouter();
  const { resolved, toggleTheme } = useTheme();
  const [menuOpen, setMenuOpen] = useState(false);

  return (
    <div className="flex min-h-dvh flex-col">
      <a href="#main-content" className="skip-link visually-hidden">
        Skip to content
      </a>

      <header className="vl-public-header">
        <div className="vl-public-inner">
          <Link to="/" className="no-underline">
            <BrandMark />
          </Link>

          <nav aria-label="Primary" className="vl-public-nav-desktop">
            {PUBLIC_LINKS.map((item) => {
              const active = pathname === item.to;
              return (
                <Link
                  key={item.to}
                  to={item.to}
                  aria-current={active ? "page" : undefined}
                  className="text-[14px] no-underline"
                  style={{
                    color: active ? "var(--text)" : "var(--muted)",
                    fontWeight: active ? 600 : 400,
                  }}
                >
                  {item.label}
                </Link>
              );
            })}
          </nav>

          <div className="flex items-center gap-2">
            <Button
              variant="quiet"
              iconOnly
              aria-label={`Switch to ${resolved === "dark" ? "light" : "dark"} theme`}
              onClick={toggleTheme}
            >
              {resolved === "dark" ? <Sun size={16} aria-hidden="true" /> : <Moon size={16} aria-hidden="true" />}
            </Button>

            <div className="vl-public-nav-desktop" style={{ gap: "8px" }}>
              {user ? (
                <Link to="/app" className="vl-btn vl-btn-primary">
                  Open app
                </Link>
              ) : IS_HF_SPACE_MODE ? (
                <Link to="/app/analyze" className="vl-btn vl-btn-primary">
                  Analyze a file
                </Link>
              ) : (
                <>
                  <Link to="/login" className="vl-btn vl-btn-quiet">
                    Log in
                  </Link>
                  <Link to="/signup" className="vl-btn vl-btn-primary">
                    Create free account
                  </Link>
                </>
              )}
            </div>

            <Button
              variant="secondary"
              iconOnly
              aria-label="Open menu"
              className="vl-public-mobile-btn"
              onClick={() => setMenuOpen(true)}
            >
              <Menu size={18} aria-hidden="true" />
            </Button>
          </div>
        </div>
      </header>

      <Drawer open={menuOpen} title="Navigation" side="right" onClose={() => setMenuOpen(false)}>
        <nav aria-label="Mobile" className="flex flex-col gap-1 p-4">
          {PUBLIC_LINKS.map((item) => (
            <Link
              key={item.to}
              to={item.to}
              onClick={() => setMenuOpen(false)}
              className="rounded-[6px] px-3 py-2.5 text-[15px] no-underline"
              style={{
                color: pathname === item.to ? "var(--accent)" : "var(--text)",
                background: pathname === item.to ? "var(--accent-tint)" : "transparent",
                fontWeight: pathname === item.to ? 500 : 400,
              }}
            >
              {item.label}
            </Link>
          ))}
          <hr className="vl-divider my-3" />
          {user ? (
            <Link to="/app" onClick={() => setMenuOpen(false)} className="vl-btn vl-btn-primary">
              Open app
            </Link>
          ) : IS_HF_SPACE_MODE ? (
            <Link to="/app/analyze" onClick={() => setMenuOpen(false)} className="vl-btn vl-btn-primary">
              Analyze a file
            </Link>
          ) : (
            <div className="flex flex-col gap-2">
              <Link to="/login" onClick={() => setMenuOpen(false)} className="vl-btn vl-btn-secondary">
                Log in
              </Link>
              <Link to="/signup" onClick={() => setMenuOpen(false)} className="vl-btn vl-btn-primary">
                Create free account
              </Link>
            </div>
          )}
        </nav>
      </Drawer>

      <main id="main-content" className="flex-1">
        {children}
      </main>

      <footer
        className="mt-16"
        style={{ background: "var(--surface)", borderBlockStart: "1px solid var(--border)" }}
      >
        <div
          className="mx-auto grid gap-8 px-6 py-12 sm:grid-cols-2 md:grid-cols-4"
          style={{ maxInlineSize: "var(--content-max)" }}
        >
          <div className="space-y-3">
            <BrandMark />
            <p className="text-[14px] vl-muted">
              Deepfake forensics for images, video, and audio. Verdicts are probabilistic estimates, never proof.
            </p>
          </div>
          <div className="space-y-2 text-[14px]">
            <p className="font-semibold">Product</p>
            <ul className="m-0 list-none space-y-1.5 p-0">
              <li><Link to="/how-it-works" className="vl-muted no-underline hover:underline">How it works</Link></li>
              <li><Link to="/models" className="vl-muted no-underline hover:underline">Models</Link></li>
              <li><Link to="/pricing" className="vl-muted no-underline hover:underline">Pricing</Link></li>
              <li><Link to="/app/analyze" className="vl-muted no-underline hover:underline">Analyze a file</Link></li>
            </ul>
          </div>
          <div className="space-y-2 text-[14px]">
            <p className="font-semibold">Developers</p>
            <ul className="m-0 list-none space-y-1.5 p-0">
              <li><Link to="/api-docs" className="vl-muted no-underline hover:underline">API docs</Link></li>
              <li><a href="/docs" target="_blank" rel="noreferrer" className="vl-muted no-underline hover:underline">OpenAPI explorer</a></li>
              <li><a href={BACKEND_DEFAULTS.repoUrl} target="_blank" rel="noreferrer" className="vl-muted no-underline hover:underline">GitHub repository</a></li>
            </ul>
          </div>
          <div className="space-y-2 text-[14px]">
            <p className="font-semibold">Legal</p>
            <ul className="m-0 list-none space-y-1.5 p-0">
              <li><Link to="/privacy" className="vl-muted no-underline hover:underline">Privacy policy (draft)</Link></li>
              <li><Link to="/terms" className="vl-muted no-underline hover:underline">Terms of use (draft)</Link></li>
              <li className="vl-muted">{BACKEND_DEFAULTS.licenseName} license</li>
            </ul>
          </div>
        </div>
      </footer>
    </div>
  );
}
