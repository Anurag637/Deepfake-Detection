import { type ReactNode, useState } from "react";
import {
  Camera,
  CreditCard,
  History,
  KeyRound,
  LayoutDashboard,
  LogOut,
  Menu,
  Moon,
  PanelLeftClose,
  PanelLeftOpen,
  ScanSearch,
  Settings,
  Sun,
} from "lucide-react";
import { IS_HF_SPACE_MODE } from "../../lib/api";
import { BACKEND_DEFAULTS } from "../../lib/constants";
import { Link, useRouter } from "../../lib/router";
import { useTheme } from "../../lib/theme";
import type { UserProfile } from "../../types/api";
import { Button, Drawer, Progress } from "../ui";
import { BrandMark } from "./BrandMark";

const PRIMARY_NAV = [
  { to: "/app", label: "Dashboard", icon: LayoutDashboard },
  { to: "/app/analyze", label: "New analysis", icon: ScanSearch },
  { to: "/app/history", label: "History", icon: History },
  { to: "/app/live", label: "Live monitor", icon: Camera },
];

const SECONDARY_NAV = [
  { to: "/app/api-keys", label: "API keys", icon: KeyRound },
  { to: "/app/usage", label: "Usage and plan", icon: CreditCard },
  { to: "/app/settings", label: "Settings", icon: Settings },
];

export interface AppLayoutProps {
  title: string;
  actions?: ReactNode;
  user: UserProfile | null;
  onLogout: () => void;
  children: ReactNode;
}

export function AppLayout({ title, actions, user, onLogout, children }: AppLayoutProps) {
  const { pathname } = useRouter();
  const { resolved, toggleTheme } = useTheme();
  const [collapsed, setCollapsed] = useState(false);
  const [mobileOpen, setMobileOpen] = useState(false);
  const [userMenuOpen, setUserMenuOpen] = useState(false);

  const isActive = (to: string) =>
    to === "/app" ? pathname === "/app" || pathname === "/app/dashboard" : pathname.startsWith(to);

  const quotaUsed = user?.scans_this_month ?? 0;
  const quotaMax = user?.monthly_scan_quota ?? BACKEND_DEFAULTS.planQuotas.free;
  const quotaPct = Math.min(100, Math.round((quotaUsed / Math.max(1, quotaMax)) * 100));
  const quotaTone = quotaPct >= 100 ? "fake" : quotaPct >= 80 ? "uncertain" : "accent";

  const renderNavLinks = (isCollapsed: boolean, onSelect?: () => void) => (
    <nav aria-label="Workspace" className="flex-1 space-y-4 overflow-y-auto px-2 py-3">
      <ul className="m-0 list-none space-y-1 p-0">
        {PRIMARY_NAV.map((item) => {
          const Icon = item.icon;
          const active = isActive(item.to);
          return (
            <li key={item.to}>
              <Link
                to={item.to}
                onClick={onSelect}
                aria-current={active ? "page" : undefined}
                title={isCollapsed ? item.label : undefined}
                className="flex items-center gap-2.5 rounded-[6px] px-2.5 py-2 text-[14px] no-underline"
                style={{
                  color: active ? "var(--accent)" : "var(--text)",
                  background: active ? "var(--accent-tint)" : "transparent",
                  fontWeight: active ? 500 : 400,
                  justifyContent: isCollapsed ? "center" : "flex-start",
                }}
              >
                <Icon size={17} aria-hidden="true" />
                {!isCollapsed && <span>{item.label}</span>}
              </Link>
            </li>
          );
        })}
      </ul>

      <hr className="vl-divider mx-1" />

      <ul className="m-0 list-none space-y-1 p-0">
        {SECONDARY_NAV.map((item) => {
          const Icon = item.icon;
          const active = isActive(item.to);
          return (
            <li key={item.to}>
              <Link
                to={item.to}
                onClick={onSelect}
                aria-current={active ? "page" : undefined}
                title={isCollapsed ? item.label : undefined}
                className="flex items-center gap-2.5 rounded-[6px] px-2.5 py-2 text-[14px] no-underline"
                style={{
                  color: active ? "var(--accent)" : "var(--text)",
                  background: active ? "var(--accent-tint)" : "transparent",
                  fontWeight: active ? 500 : 400,
                  justifyContent: isCollapsed ? "center" : "flex-start",
                }}
              >
                <Icon size={17} aria-hidden="true" />
                {!isCollapsed && <span>{item.label}</span>}
              </Link>
            </li>
          );
        })}
      </ul>
    </nav>
  );

  const renderFooter = (isCollapsed: boolean, onSelect?: () => void) => (
    <div className="space-y-3 p-3" style={{ borderBlockStart: "1px solid var(--border)" }}>
      {!isCollapsed && user && (
        <div className="space-y-1.5 px-1">
          <Progress
            label={`${quotaUsed} / ${quotaMax} this month`}
            value={quotaUsed}
            max={quotaMax}
            tone={quotaTone}
            showValue
          />
        </div>
      )}

      {user ? (
        <div className="relative">
          <button
            type="button"
            aria-expanded={userMenuOpen}
            onClick={() => setUserMenuOpen((v) => !v)}
            className="flex w-full items-center gap-2 rounded-[6px] border px-2 py-1.5 text-start cursor-pointer"
            style={{
              borderColor: "var(--border)",
              background: "var(--bg)",
              justifyContent: isCollapsed ? "center" : "flex-start",
            }}
          >
            <span
              className="flex h-7 w-7 shrink-0 items-center justify-center rounded-[6px] text-[12px] font-semibold"
              style={{ background: "var(--accent)", color: "var(--accent-contrast)" }}
              aria-hidden="true"
            >
              {user.full_name.slice(0, 2).toUpperCase()}
            </span>
            {!isCollapsed && (
              <span className="min-w-0 flex-1">
                <span className="block truncate text-[13px] font-medium" style={{ color: "var(--text)" }}>
                  {user.full_name}
                </span>
                <span className="block truncate text-[12px] vl-muted">
                  {user.plan === "free" ? "Starter" : user.plan === "pro" ? "Pro" : "Enterprise"} plan
                </span>
              </span>
            )}
          </button>

          {userMenuOpen && (
            <div
              className="absolute bottom-full left-0 z-50 mb-2 w-full min-w-[180px] rounded-[6px] border p-1"
              style={{ background: "var(--surface)", borderColor: "var(--border)" }}
            >
              <Link
                to="/app/settings"
                onClick={() => {
                  setUserMenuOpen(false);
                  onSelect?.();
                }}
                className="block rounded-[6px] px-3 py-2 text-[14px] no-underline"
                style={{ color: "var(--text)" }}
              >
                Settings
              </Link>
              <Link
                to="/"
                onClick={() => {
                  setUserMenuOpen(false);
                  onSelect?.();
                }}
                className="block rounded-[6px] px-3 py-2 text-[14px] no-underline"
                style={{ color: "var(--text)" }}
              >
                Public website
              </Link>
              <hr className="vl-divider my-1" />
              <button
                type="button"
                onClick={() => {
                  setUserMenuOpen(false);
                  onLogout();
                }}
                className="flex w-full items-center gap-2 rounded-[6px] border-0 bg-transparent px-3 py-2 text-start text-[14px] cursor-pointer"
                style={{ color: "var(--fake)" }}
              >
                <LogOut size={14} aria-hidden="true" />
                Sign out
              </button>
            </div>
          )}
        </div>
      ) : IS_HF_SPACE_MODE ? (
        <div className={isCollapsed ? "flex justify-center" : "space-y-1 px-1"}>
          {!isCollapsed && (
            <>
              <p className="text-[12px] font-medium" style={{ color: "var(--text)" }}>
                ZeroGPU mode
              </p>
              <p className="text-[12px] vl-muted">
                History saved in this browser.
              </p>
            </>
          )}
        </div>
      ) : (
        <div className={isCollapsed ? "flex justify-center" : "space-y-2"}>
          {!isCollapsed && (
            <p className="px-1 text-[12px] vl-muted">Guest mode. Sign in to save keys and quotas.</p>
          )}
          <Link
            to="/login"
            onClick={onSelect}
            className="vl-btn vl-btn-secondary w-full"
            title={isCollapsed ? "Log in" : undefined}
          >
            {isCollapsed ? "In" : "Log in"}
          </Link>
        </div>
      )}
    </div>
  );

  return (
    <div className="vl-app-shell" data-collapsed={collapsed ? "true" : "false"}>
      <a href="#main-heading" className="skip-link visually-hidden">
        Skip to main content
      </a>

      {/* Desktop collapsible sidebar */}
      <aside className="vl-sidebar-desktop">
        <div
          className="flex items-center justify-between px-3"
          style={{ blockSize: "var(--topbar-height)", borderBlockEnd: "1px solid var(--border)" }}
        >
          <Link to="/" className="no-underline overflow-hidden">
            <BrandMark collapsed={collapsed} />
          </Link>
          <Button
            variant="quiet"
            size="sm"
            iconOnly
            aria-label={collapsed ? "Expand sidebar" : "Collapse sidebar"}
            onClick={() => setCollapsed((v) => !v)}
          >
            {collapsed ? (
              <PanelLeftOpen size={16} aria-hidden="true" />
            ) : (
              <PanelLeftClose size={16} aria-hidden="true" />
            )}
          </Button>
        </div>

        {renderNavLinks(collapsed)}
        {renderFooter(collapsed)}
      </aside>

      {/* Mobile drawer (<900px) */}
      <Drawer open={mobileOpen} title="VeriLens AI" side="left" onClose={() => setMobileOpen(false)}>
        <div className="flex h-full flex-col">
          {renderNavLinks(false, () => setMobileOpen(false))}
          {renderFooter(false, () => setMobileOpen(false))}
        </div>
      </Drawer>

      {/* Main column */}
      <div className="vl-app-main-col">
        <header className="vl-app-topbar">
          <div className="flex min-w-0 items-center gap-2">
            <Button
              variant="secondary"
              size="sm"
              iconOnly
              aria-label="Open navigation menu"
              className="vl-mobile-menu-btn"
              onClick={() => setMobileOpen(true)}
            >
              <Menu size={17} aria-hidden="true" />
            </Button>
            <h1 id="main-heading" tabIndex={-1} className="truncate text-[17px] font-semibold">
              {title}
            </h1>
          </div>

          <div className="flex shrink-0 items-center gap-2">
            {actions}
            <Button
              variant="quiet"
              iconOnly
              aria-label={`Switch to ${resolved === "dark" ? "light" : "dark"} theme`}
              onClick={toggleTheme}
            >
              {resolved === "dark" ? (
                <Sun size={16} aria-hidden="true" />
              ) : (
                <Moon size={16} aria-hidden="true" />
              )}
            </Button>
          </div>
        </header>

        <main className="vl-app-content">{children}</main>
      </div>
    </div>
  );
}
