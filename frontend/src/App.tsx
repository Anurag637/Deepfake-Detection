import { useCallback, useEffect, useState } from "react";
import { api } from "./lib/api";
import { RouterProvider, matchResultId, useRouter } from "./lib/router";
import { ThemeProvider } from "./lib/theme";
import type { UserProfile } from "./types/api";
import { ToastProvider } from "./components/ui";
import { AppLayout } from "./components/layout/AppLayout";
import { PublicLayout } from "./components/layout/PublicLayout";
import { ApiDocsPage } from "./pages/public/ApiDocsPage";
import { AuthPage } from "./pages/public/AuthPage";
import { HomePage } from "./pages/public/HomePage";
import { HowItWorksPage } from "./pages/public/HowItWorksPage";
import { LegalPage } from "./pages/public/LegalPage";
import { ModelsPage } from "./pages/public/ModelsPage";
import { NotFoundPage } from "./pages/public/NotFoundPage";
import { PricingPage } from "./pages/public/PricingPage";
import { AnalyzePage } from "./pages/app/AnalyzePage";
import { ApiKeysPage } from "./pages/app/ApiKeysPage";
import { DashboardPage } from "./pages/app/DashboardPage";
import { HistoryPage } from "./pages/app/HistoryPage";
import { LiveMonitorPage } from "./pages/app/LiveMonitorPage";
import { ResultPage } from "./pages/app/ResultPage";
import { SettingsPage } from "./pages/app/SettingsPage";
import { UsagePage } from "./pages/app/UsagePage";
import { StyleguidePage } from "./pages/dev/StyleguidePage";

function AppShell() {
  const { pathname, navigate } = useRouter();
  const [user, setUser] = useState<UserProfile | null>(null);

  const refreshUser = useCallback(() => {
    api.me().then(setUser).catch(() => setUser(null));
  }, []);

  useEffect(() => {
    refreshUser();
  }, [refreshUser]);

  const handleLogout = async () => {
    await api.logout();
    setUser(null);
    navigate("/");
  };

  // Dev-only component styleguide
  if (import.meta.env.DEV && pathname === "/styleguide") {
    return <StyleguidePage />;
  }

  // App routes
  if (pathname === "/app" || pathname.startsWith("/app/")) {
    const resultId = matchResultId(pathname);
    let title = "Dashboard";
    let page = <DashboardPage />;

    if (pathname === "/app" || pathname === "/app/dashboard") {
      title = "Dashboard";
      page = <DashboardPage />;
    } else if (pathname === "/app/analyze") {
      title = "New analysis";
      page = <AnalyzePage user={user} onAnalyzed={refreshUser} />;
    } else if (resultId) {
      title = "Analysis result";
      page = <ResultPage analysisId={resultId} onDeleted={refreshUser} />;
    } else if (pathname === "/app/history") {
      title = "History";
      page = <HistoryPage />;
    } else if (pathname === "/app/live") {
      title = "Live monitor";
      page = <LiveMonitorPage onSaved={refreshUser} />;
    } else if (pathname === "/app/api-keys") {
      title = "API keys";
      page = <ApiKeysPage user={user} />;
    } else if (pathname === "/app/usage") {
      title = "Usage and plan";
      page = <UsagePage user={user} onUserUpdated={setUser} />;
    } else if (pathname === "/app/settings") {
      title = "Settings";
      page = <SettingsPage user={user} onUserUpdated={setUser} />;
    } else {
      return (
        <PublicLayout user={user}>
          <NotFoundPage />
        </PublicLayout>
      );
    }

    return (
      <AppLayout title={title} user={user} onLogout={() => void handleLogout()}>
        {page}
      </AppLayout>
    );
  }

  // Public routes
  if (pathname === "/") {
    return (
      <PublicLayout user={user}>
        <HomePage />
      </PublicLayout>
    );
  }
  if (pathname === "/how-it-works") {
    return (
      <PublicLayout user={user}>
        <HowItWorksPage />
      </PublicLayout>
    );
  }
  if (pathname === "/models") {
    return (
      <PublicLayout user={user}>
        <ModelsPage />
      </PublicLayout>
    );
  }
  if (pathname === "/pricing") {
    return (
      <PublicLayout user={user}>
        <PricingPage />
      </PublicLayout>
    );
  }
  if (pathname === "/api-docs") {
    return (
      <PublicLayout user={user}>
        <ApiDocsPage />
      </PublicLayout>
    );
  }
  if (pathname === "/privacy") {
    return (
      <PublicLayout user={user}>
        <LegalPage doc="privacy" />
      </PublicLayout>
    );
  }
  if (pathname === "/terms") {
    return (
      <PublicLayout user={user}>
        <LegalPage doc="terms" />
      </PublicLayout>
    );
  }
  if (pathname === "/login") {
    return (
      <PublicLayout user={user}>
        <AuthPage
          mode="login"
          onSuccess={(u) => {
            setUser(u);
            navigate("/app");
          }}
        />
      </PublicLayout>
    );
  }
  if (pathname === "/signup") {
    return (
      <PublicLayout user={user}>
        <AuthPage
          mode="signup"
          onSuccess={(u) => {
            setUser(u);
            navigate("/app");
          }}
        />
      </PublicLayout>
    );
  }

  return (
    <PublicLayout user={user}>
      <NotFoundPage />
    </PublicLayout>
  );
}

export default function App() {
  return (
    <ThemeProvider>
      <ToastProvider>
        <RouterProvider>
          <AppShell />
        </RouterProvider>
      </ToastProvider>
    </ThemeProvider>
  );
}
