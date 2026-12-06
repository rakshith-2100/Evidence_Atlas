import { useEffect, useState } from "react";
import { api } from "../api";
import type { Settings, SystemInfo } from "../types";
import type { Toast } from "../App";
import Modal from "./Modal";
import { Spinner } from "./Icons";

type Tab = "general" | "models" | "limits" | "system";

export default function SettingsDialog({ onClose, onToast }: {
  onClose: () => void; onToast: (t: Toast) => void;
}) {
  const [tab, setTab] = useState<Tab>("general");
  const [s, setS] = useState<Settings | null>(null);
  const [sys, setSys] = useState<SystemInfo | null>(null);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    api.settings().then(setS).catch((e) => setError(e.message));
    api.system().then(setSys).catch(() => {});
  }, []);

  const set = <K extends keyof Settings>(k: K, v: Settings[K]) => s && setS({ ...s, [k]: v });
  const setModel = (role: string, model: string) => {
    if (!s) return;
    setS({ ...s, roles: s.roles.map((r) => (r.role === role ? { ...r, value: model } : r)) });
  };

  const save = async () => {
    if (!s) return;
    setSaving(true);
    setError("");
    try {
      const { roles, prices, ...rest } = s;
      const saved = await api.saveSettings({ ...rest, models: Object.fromEntries(roles.map((r) => [r.role, r.value])) });
      setS(saved);
      onToast({ text: "Settings saved." });
      onClose();
    } catch (e: any) {
      setError(e.message);
    } finally {
      setSaving(false);
    }
  };

  const num = (v: string) => (v === "" ? null : Number(v));

  return (
    <Modal title="Settings" onClose={onClose} wide footer={
      <>
        {error && <span className="form-error small">{error}</span>}
        <button className="btn btn-ghost" onClick={onClose}>Cancel</button>
        <button className="btn btn-primary" onClick={save} disabled={!s || saving}>{saving ? <Spinner /> : null} Save</button>
      </>
    }>
      {!s ? <div className="center-fill"><Spinner /></div> : (
        <div className="settings">
          <nav className="tabs" role="tablist">
            {(["general", "models", "limits", "system"] as Tab[]).map((t) => (
              <button key={t} role="tab" aria-selected={tab === t} className={tab === t ? "active" : ""} onClick={() => setTab(t)}>
                {{ general: "General", models: "Models", limits: "Limits", system: "System" }[t]}
              </button>
            ))}
          </nav>
          <div className="tab-body">
            {tab === "general" && (
              <div className="form">
                <Field label="Default audience" help="Who new articles are written for. You can change it per research.">
                  <input value={s.audience} onChange={(e) => set("audience", e.target.value)} />
                </Field>
                <Field label="Papers to read" help="Per new research. Auto picks 6–10 from the number of sub-questions.">
                  <select value={s.max_papers ?? ""} onChange={(e) => set("max_papers", num(e.target.value))}>
                    <option value="">Auto (6–10)</option>
                    {[4, 6, 8, 10, 12].map((n) => <option key={n} value={n}>{n}</option>)}
                  </select>
                </Field>
                <Field label="Close gaps by default" help="After the first draft, search again for each open gap. Slower, about twice the cost, and it rarely closes 'no study compares X with Y' gaps.">
                  <label className="switch"><input type="checkbox" checked={s.fill} onChange={(e) => set("fill", e.target.checked)} /><span /></label>
                </Field>
              </div>
            )}

            {tab === "models" && (
              <div className="form">
                <p className="muted small">
                  Models on Amazon Bedrock, per job. The verifier must come from a different model family than the
                  reader and the writer, so that no model checks its own work. Changes apply to the next job.
                </p>
                {s.roles.map((r) => {
                  const price = s.prices[r.value];
                  return (
                    <Field key={r.role} label={r.label} help={r.help}>
                      <select value={r.value} onChange={(e) => setModel(r.role, e.target.value)}>
                        {r.choices.map((m) => <option key={m} value={m}>{m}{m === r.default ? " (default)" : ""}</option>)}
                      </select>
                      {price && <div className="muted small">${price.input} in / ${price.output} out per million tokens</div>}
                    </Field>
                  );
                })}
              </div>
            )}

            {tab === "limits" && (
              <div className="form">
                <p className="muted small">
                  Spending limits on model calls for the whole app (estimated from token counts and list prices). A job will not start
                  once a limit is reached, and a running job stops when it reaches the per-job cap or today's limit.
                  Finished steps are kept, so a stopped build can be resumed.
                </p>
                <Field label="Daily limit (USD)" help="Empty for none.">
                  <input type="number" min={0} step={0.5} value={s.daily_budget_usd ?? ""} onChange={(e) => set("daily_budget_usd", num(e.target.value))} />
                </Field>
                <Field label="Monthly limit (USD)" help="Empty for none.">
                  <input type="number" min={0} step={1} value={s.monthly_budget_usd ?? ""} onChange={(e) => set("monthly_budget_usd", num(e.target.value))} />
                </Field>
                <Field label="Each user's daily limit (USD)" help="Default for approved users; set a different one per user on the Admin page. Your own account has no personal limit, only the ones above.">
                  <input type="number" min={0} step={0.25} value={s.user_daily_usd ?? ""} onChange={(e) => set("user_daily_usd", num(e.target.value))} />
                </Field>
                <Field label="Per-job cap (USD)" help="One build or one chat turn stops past this. A build usually costs $0.30–0.60.">
                  <input type="number" min={0.05} step={0.25} value={s.job_cap_usd ?? ""} onChange={(e) => set("job_cap_usd", num(e.target.value))} />
                </Field>
                {sys && (
                  <div className="info-list">
                    <h4>Other limits</h4>
                    {sys.limits.map((l) => <div key={l.name} className="small"><b>{l.name}.</b> <span className="muted">{l.text}</span></div>)}
                  </div>
                )}
              </div>
            )}

            {tab === "system" && (
              <div className="form">
                {!sys ? <Spinner /> : (
                  <>
                    <p className="muted small">
                      Keys are read from <span className="mono">.env</span> on this computer and never sent to the browser;
                      this shows only whether each one is set.
                    </p>
                    <ul className="checklist">
                      {Object.entries(sys.configured).map(([k, v]) => (
                        <li key={k}><span className={`dot ${v ? "dot-ready" : "dot-off"}`} /> {k}<span className="muted small">{v ? "set" : "not set"}</span></li>
                      ))}
                    </ul>
                    <div className="kv small">
                      <div><span className="muted">AWS region</span><span className="mono">{sys.region}</span></div>
                      <div><span className="muted">Data folder</span><span className="mono">{sys.data_dir}</span></div>
                      <div><span className="muted">Database</span><span className="mono">{sys.database}</span></div>
                      <div><span className="muted">Mail</span><span>{sys.mail}</span></div>
                      <div><span className="muted">Admin address</span><span>{sys.admin_configured ? "set (ADMIN_EMAIL)" : "not set: sign-up is closed"}</span></div>
                      <div><span className="muted">Running now</span><span>{Object.keys(sys.running).length ? Object.entries(sys.running).map(([k, n]) => `${n} ${k}`).join(", ") : "nothing"}</span></div>
                    </div>
                  </>
                )}
              </div>
            )}
          </div>
        </div>
      )}
    </Modal>
  );
}

function Field({ label, help, children }: { label: string; help?: string; children: React.ReactNode }) {
  return (
    <div className="field">
      <div className="field-label">
        <div>{label}</div>
        {help && <div className="muted small">{help}</div>}
      </div>
      <div className="field-input">{children}</div>
    </div>
  );
}
