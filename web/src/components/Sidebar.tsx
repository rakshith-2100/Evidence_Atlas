import { useEffect, useMemo, useRef, useState } from "react";
import { api, money } from "../api";
import { useInterval } from "../hooks";
import type { Me, ResearchItem, Theme, Usage } from "../types";
import type { Dialog, Toast } from "../App";
import {
  IconChart, IconLogout, IconMore, IconNew, IconSearch, IconSettings, IconSidebar, IconUsers, Logo, Spinner,
} from "./Icons";

interface Props {
  items: ResearchItem[];
  me: Me;
  theme: Theme;
  onTheme: (t: Theme) => void;
  onSignOut: () => void;
  selected: string | null;
  onSelect: (id: string) => void;
  onNew: () => void;
  onClose: () => void;
  onOpenDialog: (d: Dialog) => void;
  onChanged: () => void;
  onToast: (t: Toast) => void;
}

function group(iso: string): string {
  const d = new Date(iso);
  const today = new Date();
  today.setHours(0, 0, 0, 0);
  const days = (today.getTime() - new Date(d).setHours(0, 0, 0, 0)) / 86400000;
  if (days <= 0) return "Today";
  if (days <= 1) return "Yesterday";
  if (days <= 7) return "Previous 7 days";
  if (days <= 30) return "Previous 30 days";
  return d.toLocaleDateString(undefined, { month: "long", year: "numeric" });
}

export default function Sidebar(p: Props) {
  const [filter, setFilter] = useState("");
  const [searching, setSearching] = useState(false);
  const [menu, setMenu] = useState<string | null>(null);
  const [renaming, setRenaming] = useState<string | null>(null);
  const [usage, setUsage] = useState<Usage | null>(null);
  const [account, setAccount] = useState(false);

  const loadUsage = () => api.usage().then(setUsage).catch(() => {});
  useEffect(() => { loadUsage(); }, []);
  useInterval(loadUsage, 30000);

  const groups = useMemo(() => {
    const f = filter.trim().toLowerCase();
    const out: [string, ResearchItem[]][] = [];
    for (const it of p.items) {
      if (f && !`${it.title} ${it.topic}`.toLowerCase().includes(f)) continue;
      const g = group(it.updated_at);
      const last = out[out.length - 1];
      if (last && last[0] === g) last[1].push(it);
      else out.push([g, [it]]);
    }
    return out;
  }, [p.items, filter]);

  const remove = async (it: ResearchItem) => {
    setMenu(null);
    if (!window.confirm(`Remove "${it.title}" from the list?\n\nIts files stay in the data folder; nothing is deleted from disk.`)) return;
    try {
      await api.remove(it.id);
      if (p.selected === it.id) p.onNew();
      p.onChanged();
    } catch (e: any) {
      p.onToast({ text: e.message, kind: "error" });
    }
  };

  const day = usage?.limits.daily_budget_usd;
  const pct = usage && day ? Math.min(100, (usage.spent.today / day) * 100) : 0;

  return (
    <aside className="sidebar">
      <div className="sb-top">
        <button className="icon-btn" title="Close sidebar" onClick={p.onClose}><IconSidebar /></button>
        <div className="sb-brand"><Logo size={20} /> Evidence Atlas</div>
        <button className="icon-btn" title="Search research" onClick={() => setSearching((s) => !s)}><IconSearch /></button>
      </div>
      <button className="sb-new" onClick={p.onNew}>
        <IconNew size={17} /> New research
      </button>
      {searching && (
        <input className="sb-search" autoFocus placeholder="Search titles and topics" value={filter}
          onChange={(e) => setFilter(e.target.value)} onKeyDown={(e) => e.key === "Escape" && (setFilter(""), setSearching(false))} />
      )}
      <nav className="sb-list" onScroll={() => setMenu(null)}>
        {groups.length === 0 && (
          <div className="sb-empty">{filter ? "Nothing matches." : "No research yet. Start one above."}</div>
        )}
        {groups.map(([g, list]) => (
          <div key={g} className="sb-group">
            <div className="sb-group-title">{g}</div>
            {list.map((it) => (
              <div key={it.id} className={`sb-item ${p.selected === it.id ? "active" : ""}`}>
                {renaming === it.id ? (
                  <RenameBox item={it} done={() => { setRenaming(null); p.onChanged(); }} onToast={p.onToast} />
                ) : (
                  <button className="sb-item-btn" onClick={() => p.onSelect(it.id)} title={it.topic}>
                    <span className="sb-item-title">{it.title}</span>
                    {it.owner && <span className="sb-owner" title={`${it.owner}'s research`}>{it.owner.split(" ")[0]}</span>}
                    {it.busy ? <Spinner size={12} /> : it.status !== "ready" ? (
                      <span className={`dot dot-${it.status}`} title={it.status} />
                    ) : null}
                  </button>
                )}
                <button className="icon-btn sb-more" title="More" onClick={() => setMenu(menu === it.id ? null : it.id)}>
                  <IconMore size={16} />
                </button>
                {menu === it.id && (
                  <Menu onClose={() => setMenu(null)}>
                    <button onClick={() => { setMenu(null); setRenaming(it.id); }}>Rename</button>
                    <button className="danger" onClick={() => remove(it)}>Remove from list</button>
                  </Menu>
                )}
              </div>
            ))}
          </div>
        ))}
      </nav>
      <div className="sb-bottom">
        <button className="sb-usage" onClick={() => p.onOpenDialog("usage")} title="Usage and limits">
          <IconChart size={17} />
          <span className="sb-usage-text">
            <span>Usage</span>
            <span className="muted small">
              {usage ? `${money(usage.spent.today)} today${day ? ` of ${money(day, 0)}` : ""}` : "…"}
            </span>
          </span>
          {day ? <span className="meter" aria-hidden="true"><span style={{ width: `${pct}%` }} className={pct >= 90 ? "warn" : ""} /></span> : null}
        </button>
        {p.me.admin && (
          <button className="sb-row" onClick={() => p.onOpenDialog("admin")}>
            <IconUsers size={17} /> Users
            {p.me.pending ? <span className="sb-badge" title="Waiting for your approval">{p.me.pending}</span> : null}
          </button>
        )}
        {p.me.admin && (
          <button className="sb-row" onClick={() => p.onOpenDialog("settings")}>
            <IconSettings size={17} /> Settings
          </button>
        )}
        <div className="sb-account-wrap">
          <button className="sb-row sb-account" onClick={() => setAccount((a) => !a)} title={p.me.user.email}>
            <span className="avatar" aria-hidden="true">{p.me.user.name.trim().charAt(0).toUpperCase() || "?"}</span>
            <span className="sb-account-text">
              <span>{p.me.user.name}</span>
              <span className="muted small">{p.me.admin ? "Admin" : p.me.user.email}</span>
            </span>
          </button>
          {account && (
            <Menu onClose={() => setAccount(false)}>
              <div className="menu-label">Theme</div>
              {(["system", "light", "dark"] as Theme[]).map((t) => (
                <button key={t} className={p.theme === t ? "checked" : ""} onClick={() => { p.onTheme(t); setAccount(false); }}>
                  {{ system: "Match the system", light: "Light", dark: "Dark" }[t]}
                </button>
              ))}
              <hr />
              <button onClick={() => { setAccount(false); p.onSignOut(); }}><IconLogout size={15} /> Sign out</button>
            </Menu>
          )}
        </div>
      </div>
    </aside>
  );
}

function Menu({ children, onClose }: { children: React.ReactNode; onClose: () => void }) {
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const on = (e: MouseEvent) => { if (ref.current && !ref.current.contains(e.target as Node)) onClose(); };
    const t = window.setTimeout(() => document.addEventListener("mousedown", on), 0);
    return () => { window.clearTimeout(t); document.removeEventListener("mousedown", on); };
  }, [onClose]);
  return <div className="menu" ref={ref}>{children}</div>;
}

function RenameBox({ item, done, onToast }: { item: ResearchItem; done: () => void; onToast: (t: Toast) => void }) {
  const [v, setV] = useState(item.title);
  const save = async () => {
    const t = v.trim();
    if (t && t !== item.title) {
      try { await api.rename(item.id, t); } catch (e: any) { onToast({ text: e.message, kind: "error" }); }
    }
    done();
  };
  return (
    <input className="sb-rename" autoFocus value={v} onChange={(e) => setV(e.target.value)} onBlur={save}
      onKeyDown={(e) => { if (e.key === "Enter") save(); if (e.key === "Escape") done(); }} />
  );
}
