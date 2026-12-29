import {
  type AnchorHTMLAttributes,
  type MouseEvent,
  type ReactNode,
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useState,
} from "react";

interface RouterContextValue {
  pathname: string;
  search: string;
  hash: string;
  navigate: (to: string, opts?: { replace?: boolean }) => void;
  setSearchParams: (updates: Record<string, string | null | undefined>, replace?: boolean) => void;
}

const RouterContext = createContext<RouterContextValue | null>(null);

function normalizePath(p: string): string {
  if (!p) return "/";
  const clean = p.startsWith("/") ? p : `/${p}`;
  return clean.length > 1 && clean.endsWith("/") ? clean.slice(0, -1) : clean;
}

export function RouterProvider({ children }: { children: ReactNode }) {
  const [loc, setLoc] = useState(() => ({
    pathname: normalizePath(window.location.pathname),
    search: window.location.search,
    hash: window.location.hash,
  }));

  // Migrate any legacy #/app/* links smoothly on first load
  useEffect(() => {
    const rawHash = window.location.hash;
    if (rawHash.startsWith("#/")) {
      const target = rawHash.slice(1);
      const map: Record<string, string> = {
        "/": "/",
        "/login": "/login",
        "/signup": "/signup",
        "/app/overview": "/app",
        "/app/analyze": "/app/analyze",
        "/app/webcam": "/app/live",
        "/app/history": "/app/history",
        "/app/developers": "/app/api-keys",
        "/app/models": "/models",
        "/app/billing": "/app/usage",
        "/app/settings": "/app/settings",
        "/app/about": "/how-it-works",
      };
      const next = map[target] || "/";
      window.history.replaceState(null, "", next);
      setLoc({ pathname: normalizePath(next), search: "", hash: "" });
    }
  }, []);

  useEffect(() => {
    const onPop = () => {
      setLoc({
        pathname: normalizePath(window.location.pathname),
        search: window.location.search,
        hash: window.location.hash,
      });
    };
    window.addEventListener("popstate", onPop);
    return () => window.removeEventListener("popstate", onPop);
  }, []);

  const navigate = useCallback((to: string, opts?: { replace?: boolean }) => {
    const url = new URL(to, window.location.origin);
    const nextPath = normalizePath(url.pathname);
    const full = `${nextPath}${url.search}${url.hash}`;
    if (opts?.replace) {
      window.history.replaceState(null, "", full);
    } else {
      window.history.pushState(null, "", full);
    }
    setLoc({ pathname: nextPath, search: url.search, hash: url.hash });
    if (!url.hash) {
      window.scrollTo({ top: 0 });
    }
  }, []);

  const setSearchParams = useCallback(
    (updates: Record<string, string | null | undefined>, replace = true) => {
      const sp = new URLSearchParams(window.location.search);
      Object.entries(updates).forEach(([k, v]) => {
        if (v === null || v === undefined || v === "") sp.delete(k);
        else sp.set(k, v);
      });
      const qs = sp.toString();
      const full = `${normalizePath(window.location.pathname)}${qs ? `?${qs}` : ""}${window.location.hash}`;
      if (replace) window.history.replaceState(null, "", full);
      else window.history.pushState(null, "", full);
      setLoc((prev) => ({ ...prev, search: qs ? `?${qs}` : "" }));
    },
    []
  );

  const value = useMemo(
    () => ({ pathname: loc.pathname, search: loc.search, hash: loc.hash, navigate, setSearchParams }),
    [loc.pathname, loc.search, loc.hash, navigate, setSearchParams]
  );

  return <RouterContext.Provider value={value}>{children}</RouterContext.Provider>;
}

export function useRouter(): RouterContextValue {
  const ctx = useContext(RouterContext);
  if (!ctx) throw new Error("useRouter must be used inside RouterProvider");
  return ctx;
}

export function matchResultId(pathname: string): string | null {
  const m = pathname.match(/^\/app\/results\/([a-zA-Z0-9_-]+)$/);
  return m ? decodeURIComponent(m[1]) : null;
}

interface LinkProps extends AnchorHTMLAttributes<HTMLAnchorElement> {
  to: string;
  replace?: boolean;
}

export function Link({ to, replace, onClick, children, ...rest }: LinkProps) {
  const { navigate } = useRouter();
  const handleClick = (e: MouseEvent<HTMLAnchorElement>) => {
    onClick?.(e);
    if (
      e.defaultPrevented ||
      e.button !== 0 ||
      e.metaKey ||
      e.altKey ||
      e.ctrlKey ||
      e.shiftKey ||
      rest.target === "_blank"
    ) {
      return;
    }
    e.preventDefault();
    navigate(to, { replace });
  };

  return (
    <a href={to} onClick={handleClick} {...rest}>
      {children}
    </a>
  );
}
