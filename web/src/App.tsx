import { useCallback, useEffect, useState } from "react";
import { SIGNED_OUT, api } from "./api";
import { useInterval, useRoute } from "./hooks";
import type { Me, ResearchItem, Theme, User } from "./types";
import AuthScreen from "./components/AuthScreen";
import AdminDialog from "./components/AdminDialog";
import Sidebar from "./components/Sidebar";
import NewResearch from "./components/NewResearch";
import ResearchView from "./components/ResearchView";
import SettingsDialog from "./components/SettingsDialog";
import UsageDialog from "./components/UsageDialog";
import { IconSidebar } from "./components/Icons";

export type Toast = { text: string; kind?: "error" | "info" } | null;
export type Dialog = "settings" | "usage" | "admin";

type Auth = { state: "loading" } | { state: "out"; user: User | null; signupOpen: boolean } | { state: "in"; me: Me };

function initialDialog(): Dialog | null {
  // Deep links: #usage, #settings, #admin, and /admin?user=<id> from the approval email.
  if (window.location.pathname === "/admin") return "admin";
  const h = window.location.hash.slice(1);
  return h === "usage" || h === "settings" || h === "admin" ? h : null;
}

export default function App() {
  const [auth, setAuth] = useState<Auth>({ state: "loading" });
  const [theme, setThemeState] = useState<Theme>(() => (localStorage.getItem("atlas.theme") as Theme) || "system");
  const setTheme = (t: Theme) => { localStorage.setItem("atlas.theme", t); setThemeState(t); };

  const check = useCallback(async () => {
    const onAuthPage = ["/verify", "/reset"].includes(window.location.pathname);
    try {
      const a = await api.authMe();
      if (a.user && a.user.status === "approved" && !onAuthPage) {
        setAuth({ state: "in", me: await api.me() });
      } else {
        setAuth({ state: "out", user: onAuthPage ? null : a.user, signupOpen: a.signup_open });
      }
    } catch {
      window.setTimeout(check, 3000);  // the server may be restarting
    }
  }, []);

  useEffect(() => { check(); }, [check]);
  useEffect(() => {
    const on = () => setAuth((a) => (a.state === "in" ? { state: "out", user: null, signupOpen: true } : a));
    window.addEventListener(SIGNED_OUT, on);
    return () => window.removeEventListener(SIGNED_OUT, on);
  }, []);

  useEffect(() => {
    const root = document.documentElement;
    const dark = theme === "dark" || (theme === "system" && window.matchMedia("(prefers-color-scheme: dark)").matches);
    root.dataset.theme = dark ? "dark" : "light";
  }, [theme]);

  if (auth.state === "loading") return <div className="auth" />;
  if (auth.state === "out") return <AuthScreen user={auth.user} signupOpen={auth.signupOpen} onSignedIn={check} />;
  return <Workspace me={auth.me} theme={theme} onTheme={setTheme}
    onMe={() => api.me().then((me) => setAuth({ state: "in", me })).catch(() => {})}
    onSignOut={async () => { await api.logout().catch(() => {}); window.history.replaceState(null, "", "/"); check(); }} />;
}

function Workspace({ me, theme, onTheme, onMe, onSignOut }: {
  me: Me; theme: Theme; onTheme: (t: Theme) => void; onMe: () => void; onSignOut: () => void;
}) {
  const [items, setItems] = useState<ResearchItem[]>([]);
  const [loaded, setLoaded] = useState(false);
  const [selected, select] = useRoute();
  const [dialog, setDialogState] = useState<Dialog | null>(() => {
    const d = initialDialog();
    return d === "admin" && !me.admin ? null : d === "settings" && !me.admin ? null : d;
  });
  const [focusUser] = useState(() => new URLSearchParams(window.location.search).get("user"));
  const [sidebar, setSidebar] = useState(() => window.innerWidth > 900);
  const [toast, setToast] = useState<Toast>(null);

  const setDialog = (d: Dialog | null) => {
    if (!d && (window.location.pathname === "/admin" || window.location.hash)) {
      window.history.replaceState(null, "", window.location.pathname === "/admin" ? "/" : window.location.pathname);
    }
    setDialogState(d);
  };

  const refresh = useCallback(async () => {
    try {
      setItems(await api.list());
      setLoaded(true);
    } catch (e: any) {
      if (e.status !== 401) setToast({ text: `Cannot reach the server: ${e.message}`, kind: "error" });
    }
  }, []);

  useEffect(() => { refresh(); }, [refresh]);

  // The list shows which items are working; poll faster while any is.
  useInterval(refresh, items.some((i) => i.busy) ? 3000 : 20000);
  useInterval(onMe, me.admin ? 60000 : null);  // the pending-requests badge

  useEffect(() => {
    if (!toast) return;
    const t = window.setTimeout(() => setToast(null), toast.kind === "error" ? 8000 : 4000);
    return () => window.clearTimeout(t);
  }, [toast]);

  const current = items.find((i) => i.id === selected) || null;
  useEffect(() => {
    document.title = current ? `${current.title} · Evidence Atlas` : "Evidence Atlas";
  }, [current]);

  return (
    <div className={`app ${sidebar ? "" : "sidebar-closed"}`}>
      {sidebar && (
        <Sidebar
          items={items}
          me={me}
          theme={theme}
          onTheme={onTheme}
          onSignOut={onSignOut}
          selected={selected}
          onSelect={(id) => { select(id); if (window.innerWidth <= 900) setSidebar(false); }}
          onNew={() => select(null)}
          onClose={() => setSidebar(false)}
          onOpenDialog={setDialog}
          onChanged={refresh}
          onToast={setToast}
        />
      )}
      <main className="main">
        {!sidebar && (
          <button className="icon-btn floating-open" title="Open sidebar" onClick={() => setSidebar(true)}>
            <IconSidebar />
          </button>
        )}
        {selected ? (
          <ResearchView key={selected} id={selected} onChanged={refresh} onToast={setToast}
            onMissing={() => select(null)} />
        ) : (
          <NewResearch
            ready={loaded}
            defaults={me.defaults}
            onCreated={async (id) => { await refresh(); select(id); }}
            onToast={setToast}
          />
        )}
      </main>
      {dialog === "settings" && (
        <SettingsDialog onClose={() => { setDialog(null); onMe(); }} onToast={setToast} />
      )}
      {dialog === "admin" && (
        <AdminDialog focus={focusUser} onClose={() => { setDialog(null); onMe(); }} onChanged={onMe} onToast={setToast} />
      )}
      {dialog === "usage" && <UsageDialog onClose={() => setDialog(null)} onOpen={(id) => { setDialog(null); select(id); }} />}
      {toast && <div className={`toast ${toast.kind === "error" ? "toast-error" : ""}`} role="status">{toast.text}</div>}
    </div>
  );
}
