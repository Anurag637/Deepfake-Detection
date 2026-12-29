import { useCallback, useEffect, useState } from "react";
import {
  Camera,
  Code2,
  Cpu,
  CreditCard,
  Globe,
  History,
  Info,
  LayoutDashboard,
  LogOut,
  Menu,
  Moon,
  ScanSearch,
  Settings,
  ShieldCheck,
  Sun,
  X,
} from "lucide-react";
import { api } from "./lib/api";
import type { HealthResponse, UserProfile } from "./types/api";
import { AboutPage } from "./pages/AboutPage";
import { AnalyzePage } from "./pages/AnalyzePage";
import { AuthPage } from "./pages/AuthPage";
import { BillingPage } from "./pages/BillingPage";
import { DashboardPage } from "./pages/DashboardPage";
import { DevelopersPage } from "./pages/DevelopersPage";
import { HistoryPage } from "./pages/HistoryPage";
import { LandingPage } from "./pages/LandingPage";
import { ModelsLabPage } from "./pages/ModelsLabPage";
import { SettingsPage } from "./pages/SettingsPage";
import { WebcamPage } from "./pages/WebcamPage";

type AppRoute =
  | "overview"
  | "analyze"
  | "webcam"
  | "history"
  | "developers"
  | "models"
  | "billing"
  | "settings"
  | "about";

type ViewMode = "landing" | "login" | "signup" | "app";

const NAV_GROUPS: Array<{
  title: string;
  items: Array<{ id: AppRoute; label: string; icon: typeof ScanSearch }>;
}> = [
  {
    title: "Forensics Studio",
    items: [
      { id: "overview", label: "Overview", icon: LayoutDashboard },
      { id: "analyze", label: "Analyze Media", icon: ScanSearch },
      { id: "webcam", label: "Live Webcam", icon: Camera },
      { id: "history", label: "Case History", icon: History },
    ],
  },
  {
    title: "Platform & ML",
    items: [
      { id: "developers", label: "Developer API", icon: Code2 },
      { id: "models", label: "Models & Lab", icon: Cpu },
      { id: "billing", label: "Usage & Plans", icon: CreditCard },
      { id: "settings", label: "Settings", icon: Settings },
      { id: "about", label: "About", icon: Info },
    ],
  },
];

function parseInitialLocation(): { view: ViewMode; route: AppRoute } {
  const hash = window.location.hash.replace(/^#\/?/, "");
  if (hash === "login") return { view: "login", route: "overview" };
  if (hash === "signup") return { view: "signup", route: "overview" };
  if (hash.startsWith("app/")) {
    const r = hash.slice(4) as AppRoute;
    const valid: AppRoute[] = [
      "overview",
      "analyze",
      "webcam",
      "history",
      "developers",
      "models",
      "billing",
      "settings",
      "about",
    ];
    if (valid.includes(r)) return { view: "app", route: r };
  }
  return { view: "landing", route: "overview" };
}

export default function App() {
  const init = parseInitialLocation();
  const [view, setView] = useState<ViewMode>(init.view);
  const [route, setRoute] = useState<AppRoute>(init.route);
  const [mobileNavOpen, setMobileNavOpen] = useState(false);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [user, setUser] = useState<UserProfile | null>(null);
  const [theme, setTheme] = useState<"system" | "dark" | "light">(() => {
    const saved = window.localStorage.getItem("vl-theme");
    return saved === "dark" || saved === "light" ? saved : "dark";
  });

  useEffect(() => {
    const root = document.documentElement;
    if (theme === "system") root.removeAttribute("data-theme");
    else root.setAttribute("data-theme", theme);
    window.localStorage.setItem("vl-theme", theme);
  }, [theme]);

  const fetchHealth = useCallback(() => {
    api.health().then(setHealth).catch(() => setHealth(null));
  }, []);

  const refreshUser = useCallback(() => {
    api.me().then(setUser).catch(() => setUser(null));
  }, []);

  useEffect(() => {
    fetchHealth();
    refreshUser();
    const id = window.setInterval(fetchHealth, 25000);
    return () => window.clearInterval(id);
  }, [fetchHealth, refreshUser]);

  // Keep URL hash in sync for refreshable deep links
  useEffect(() => {
    const nextHash =
      view === "landing"
        ? "#/"
        : view === "login"
          ? "#/login"
          : view === "signup"
            ? "#/signup"
            : `#/app/${route}`;
    if (window.location.hash !== nextHash) {
      window.history.replaceState(null, "", nextHash);
    }
  }, [view, route]);

  const goApp = (target: string = "overview") => {
    setRoute(target as AppRoute);
    setView("app");
    setMobileNavOpen(false);
    window.scrollTo({ top: 0 });
  };

  const toggleTheme = () => setTheme((prev) => (prev === "dark" ? "light" : "dark"));

  const handleLogout = async () => {
    await api.logout();
    setUser(null);
    setView("landing");
  };

  if (view === "landing") {
    return (
      <LandingPage
        user={user}
        health={health}
        theme={theme}
        onToggleTheme={toggleTheme}
        onLaunchApp={goApp}
        onNavigateAuth={(mode) => {
          setView(mode);
          window.scrollTo({ top: 0 });
        }}
      />
    );
  }

  if (view === "login" || view === "signup") {
    return (
      <AuthPage
        initialMode={view}
        onSuccess={(u) => {
          setUser(u);
          goApp("overview");
        }}
        onBackHome={() => setView("landing")}
      />
    );
  }

  const quotaPct = user
    ? Math.min(100, Math.round((user.scans_this_month / Math.max(1, user.monthly_scan_quota)) * 100))
    : 0;

  return (
    <div className="min-h-dvh lg:grid lg:grid-cols-[256px_1fr]">
      <a href="#main-heading" className="skip-link visually-hidden">
        Skip to main content
      </a>

      {/* SaaS Console Sidebar */}
      <aside
        className={`fixed inset-y-0 left-0 z-40 flex w-[256px] flex-col border-r transition-transform lg:sticky lg:top-0 lg:h-dvh lg:translate-x-0 ${
          mobileNavOpen ? "translate-x-0" : "-translate-x-full"
        }`}
        style={{
          background: "var(--bg-surface)",
          borderColor: "var(--border-subtle)",
        }}
      >
        <div
          className="flex items-center justify-between border-b px-4 py-4"
          style={{ borderColor: "var(--border-subtle)" }}
        >
          <button
            type="button"
            onClick={() => setView("landing")}
            className="flex items-center gap-2.5 text-start"
            style={{ background: "none", border: 0, cursor: "pointer", padding: 0, color: "inherit" }}
          >
            <span
              className="flex h-9 w-9 items-center justify-center rounded-xl"
              style={{ background: "var(--accent)", color: "var(--accent-contrast)" }}
              aria-hidden="true"
            >
              <ShieldCheck size={20} />
            </span>
            <div>
              <p className="text-sm font-bold leading-tight" style={{ fontFamily: "var(--font-display)" }}>
                VeriLens AI
              </p>
              <p className="font-mono text-[10px]" style={{ color: "var(--text-muted)" }}>
                CLOUD STUDIO v2.0
              </p>
            </div>
          </button>
          <button
            type="button"
            className="btn-ghost p-1.5 lg:hidden"
            aria-label="Close navigation menu"
            onClick={() => setMobileNavOpen(false)}
          >
            <X size={16} aria-hidden="true" />
          </button>
        </div>

        <nav aria-label="Primary" className="flex-1 space-y-5 overflow-y-auto p-3">
          {NAV_GROUPS.map((group) => (
            <div key={group.title}>
              <p
                className="mb-1.5 px-3 text-[10px] font-semibold uppercase tracking-wider"
                style={{ color: "var(--text-muted)" }}
              >
                {group.title}
              </p>
              <ul className="space-y-0.5">
                {group.items.map((item) => {
                  const Icon = item.icon;
                  const active = route === item.id;
                  return (
                    <li key={item.id}>
                      <button
                        type="button"
                        aria-current={active ? "page" : undefined}
                        onClick={() => goApp(item.id)}
                        className="flex w-full items-center gap-2.5 rounded-lg px-3 py-2 text-sm font-medium transition-colors"
                        style={
                          active
                            ? {
                                background: "var(--accent-soft)",
                                color: "var(--accent)",
                                borderInlineStart: "3px solid var(--accent)",
                              }
                            : { color: "var(--text-secondary)" }
                        }
                      >
                        <Icon size={16} aria-hidden="true" />
                        <span>{item.label}</span>
                      </button>
                    </li>
                  );
                })}
              </ul>
            </div>
          ))}
        </nav>

        {/* Sidebar Footer: Account + Quota + Theme */}
        <div className="space-y-2.5 border-t p-3 text-xs" style={{ borderColor: "var(--border-subtle)" }}>
          {user ? (
            <div className="surface-subtle space-y-2 p-3">
              <div className="flex items-center gap-2.5">
                <span
                  className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full font-bold text-xs"
                  style={{ background: "var(--accent)", color: "var(--accent-contrast)" }}
                  aria-hidden="true"
                >
                  {user.full_name.slice(0, 2).toUpperCase()}
                </span>
                <div className="min-w-0 flex-1">
                  <p className="truncate font-semibold">{user.full_name}</p>
                  <p className="truncate font-mono text-[10px]" style={{ color: "var(--text-muted)" }}>
                    {user.plan.toUpperCase()} · {user.scans_this_month}/{user.monthly_scan_quota}
                  </p>
                </div>
              </div>
              <progress className="vl-progress" aria-label="Monthly quota" value={quotaPct} max={100} />
              <div className="flex gap-1.5 pt-0.5">
                <button type="button" className="btn-ghost flex-1 justify-center py-1 text-[11px]" onClick={() => setView("landing")}>
                  <Globe size={12} aria-hidden="true" />
                  Site
                </button>
                <button type="button" className="btn-ghost flex-1 justify-center py-1 text-[11px]" onClick={handleLogout}>
                  <LogOut size={12} aria-hidden="true" />
                  Sign out
                </button>
              </div>
            </div>
          ) : (
            <div className="surface-subtle space-y-2 p-3">
              <p className="font-semibold">Guest Sandbox</p>
              <p className="text-[11px]" style={{ color: "var(--text-muted)" }}>
                Sign in to unlock API keys and workspace quotas.
              </p>
              <button type="button" className="btn-primary w-full justify-center py-1.5 text-xs" onClick={() => setView("login")}>
                Sign In / Demo
              </button>
            </div>
          )}

          <div className="flex items-center justify-between gap-2 px-1">
            <span className="truncate font-mono text-[10px]" style={{ color: health ? "var(--tone-safe)" : "var(--tone-danger)" }}>
              ● {health?.gpu_name ? health.gpu_name.replace("NVIDIA GeForce ", "") : health ? "CPU Ready" : "API Offline"}
            </span>
            <button type="button" onClick={toggleTheme} className="btn-ghost p-1.5" aria-label="Toggle color theme">
              {theme === "dark" ? <Sun size={14} aria-hidden="true" /> : <Moon size={14} aria-hidden="true" />}
            </button>
          </div>
        </div>
      </aside>

      {/* Mobile Scrim */}
      {mobileNavOpen && (
        <button
          type="button"
          className="fixed inset-0 z-30 lg:hidden"
          style={{ background: "rgba(0,0,0,0.5)" }}
          aria-label="Close navigation menu"
          onClick={() => setMobileNavOpen(false)}
        />
      )}

      {/* Main Content */}
      <div className="flex min-w-0 flex-col">
        <div
          className="sticky top-0 z-20 flex items-center justify-between border-b px-4 py-2.5 lg:hidden"
          style={{ background: "var(--bg-surface)", borderColor: "var(--border-subtle)" }}
        >
          <button
            type="button"
            className="btn-ghost p-2"
            aria-label="Open navigation menu"
            onClick={() => setMobileNavOpen(true)}
          >
            <Menu size={18} aria-hidden="true" />
          </button>
          <span className="text-sm font-bold" style={{ fontFamily: "var(--font-display)" }}>
            VeriLens AI
          </span>
          <button type="button" className="btn-ghost p-2" aria-label="Toggle color theme" onClick={toggleTheme}>
            {theme === "dark" ? <Sun size={16} aria-hidden="true" /> : <Moon size={16} aria-hidden="true" />}
          </button>
        </div>

        <main className="mx-auto w-full max-w-[1380px] flex-1 p-4 sm:p-6 lg:p-8">
          {route === "overview" && (
            <DashboardPage user={user} health={health} onNavigate={goApp} />
          )}
          {route === "analyze" && (
            <AnalyzePage
              onAnalyzed={() => {
                fetchHealth();
                refreshUser();
              }}
            />
          )}
          {route === "webcam" && (
            <WebcamPage
              onSaved={() => {
                fetchHealth();
                refreshUser();
              }}
            />
          )}
          {route === "history" && <HistoryPage />}
          {route === "developers" && (
            <DevelopersPage user={user} onRequireAuth={() => setView("login")} />
          )}
          {route === "models" && <ModelsLabPage />}
          {route === "billing" && (
            <BillingPage
              user={user}
              onUserUpdated={setUser}
              onRequireAuth={() => setView("login")}
            />
          )}
          {route === "settings" && <SettingsPage />}
          {route === "about" && <AboutPage />}
        </main>
      </div>
    </div>
  );
}
