import { useEffect, useState } from "react";
import { api, money } from "../api";
import type { Usage } from "../types";
import Modal from "./Modal";
import { Spinner } from "./Icons";

export default function UsageDialog({ onClose, onOpen }: { onClose: () => void; onOpen: (id: string) => void }) {
  const [u, setU] = useState<Usage | null>(null);
  const [error, setError] = useState("");
  const [asTable, setAsTable] = useState(false);

  useEffect(() => { api.usage().then(setU).catch((e) => setError(e.message)); }, []);

  return (
    <Modal title="Usage and limits" onClose={onClose} wide>
      {error && <div className="form-error">{error}</div>}
      {!u ? <div className="center-fill"><Spinner /></div> : (
        <div className="usage">
          <div className="tiles tiles-3">
            <Meter label="Today" value={u.spent.today} limit={u.limits.daily_budget_usd} />
            <Meter label="This month" value={u.spent.month} limit={u.limits.monthly_budget_usd} />
            <div className="tile">
              <div className="tile-value">{money(u.spent.all)}</div>
              <div className="tile-label muted small">all time · {u.spent.calls.toLocaleString()} model calls</div>
            </div>
          </div>
          <p className="muted small">
            {u.scope === "you" ? "Your own use. " : "Everyone's use. "}
            {u.limits.job_cap_usd ? `Each job stops at ${money(u.limits.job_cap_usd)}. ` : ""}
            {u.scope === "you" ? "Your daily limit resets at midnight; the admin can raise it. " : "Change limits in Settings → Limits. "}
            {u.note}
          </p>

          <section className="usage-sec">
            <div className="sec-head">
              <h3>Spending per day, last 30 days</h3>
              <button className="link-btn small" onClick={() => setAsTable((v) => !v)}>{asTable ? "Show chart" : "Show as table"}</button>
            </div>
            {asTable ? (
              <table className="table small">
                <thead><tr><th>Day</th><th className="num">Model calls</th><th className="num">Cost</th></tr></thead>
                <tbody>
                  {u.daily.filter((d) => d.calls).reverse().map((d) => (
                    <tr key={d.day}><td>{fmtDay(d.day, true)}</td><td className="num">{d.calls.toLocaleString()}</td><td className="num">{money(d.cost)}</td></tr>
                  ))}
                </tbody>
              </table>
            ) : <DailyChart days={u.daily} />}
          </section>

          {u.users && u.users.length > 0 && (
            <section className="usage-sec">
              <h3>By user</h3>
              <table className="table small">
                <thead><tr><th>User</th><th className="num">Research</th><th className="num">Today</th><th className="num">Daily limit</th><th className="num">All time</th></tr></thead>
                <tbody>
                  {u.users.map((x) => (
                    <tr key={x.id}>
                      <td>{x.name} <span className="muted">{x.email}</span></td>
                      <td className="num">{x.research}</td><td className="num">{money(x.spent_today)}</td>
                      <td className="num">{x.role === "admin" ? "–" : money(x.limit_usd)}</td><td className="num">{money(x.spent_all)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              <p className="muted small">The admin's research also includes items from before accounts existed.</p>
            </section>
          )}

          <div className="usage-grid">
            <section className="usage-sec">
              <h3>By research</h3>
              <table className="table small">
                <thead><tr><th>Research</th><th className="num">Calls</th><th className="num">Cost</th></tr></thead>
                <tbody>
                  {u.research.map((r) => (
                    <tr key={r.id}>
                      <td><button className="link-btn" onClick={() => onOpen(r.id)} title={r.title}>{r.title.length > 46 ? r.title.slice(0, 45) + "…" : r.title}</button></td>
                      <td className="num">{r.calls.toLocaleString()}</td><td className="num">{money(r.cost)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </section>
            <section className="usage-sec">
              <h3>By activity</h3>
              <table className="table small">
                <thead><tr><th>Activity</th><th className="num">Calls</th><th className="num">Cost</th></tr></thead>
                <tbody>
                  {u.activities.map((a) => (
                    <tr key={a.activity}><td>{a.activity}</td><td className="num">{a.calls.toLocaleString()}</td><td className="num">{money(a.cost)}</td></tr>
                  ))}
                </tbody>
              </table>
            </section>
          </div>

          <section className="usage-sec">
            <h3>By model</h3>
            <table className="table small">
              <thead><tr><th>Model</th><th className="num">Calls</th><th className="num">Input tokens</th><th className="num">Output tokens</th><th className="num">Cost</th></tr></thead>
              <tbody>
                {u.models.map((m) => (
                  <tr key={m.model_id}>
                    <td className="mono">{m.model_id}</td><td className="num">{m.calls.toLocaleString()}</td>
                    <td className="num">{fmtTokens(m.input_tokens)}</td><td className="num">{fmtTokens(m.output_tokens)}</td>
                    <td className="num">{money(m.cost)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </section>
        </div>
      )}
    </Modal>
  );
}

function Meter({ label, value, limit }: { label: string; value: number; limit: number | null }) {
  const pct = limit ? Math.min(100, (value / limit) * 100) : 0;
  return (
    <div className="tile">
      <div className="tile-value">{money(value)}</div>
      <div className="tile-label muted small">{label}{limit ? ` · limit ${money(limit, 0)}` : " · no limit"}</div>
      {limit ? (
        <div className="meter meter-wide" role="meter" aria-valuemin={0} aria-valuemax={limit} aria-valuenow={value} aria-label={`${label} spending`}>
          <span style={{ width: `${pct}%` }} className={pct >= 90 ? "warn" : ""} />
        </div>
      ) : null}
    </div>
  );
}

function fmtTokens(n: number): string {
  if (n >= 1e6) return `${(n / 1e6).toFixed(1)}M`;
  if (n >= 1e3) return `${Math.round(n / 1e3)}k`;
  return String(n);
}

function fmtDay(d: string, long = false): string {
  const dt = new Date(`${d}T12:00:00`);
  return dt.toLocaleDateString(undefined, long ? { weekday: "short", day: "numeric", month: "short" } : { day: "numeric", month: "short" });
}

function niceMax(v: number): number {
  if (v <= 0) return 1;
  const p = Math.pow(10, Math.floor(Math.log10(v)));
  for (const m of [1, 2, 2.5, 5, 10]) if (m * p >= v) return m * p;
  return 10 * p;
}

/** One series (daily cost): thin bars with rounded data-ends on a recessive grid, a tooltip per bar. */
function DailyChart({ days }: { days: Usage["daily"] }) {
  const [hover, setHover] = useState<number | null>(null);
  const W = 680, H = 200, L = 44, R = 8, T = 10, B = 26;
  const pw = W - L - R, ph = H - T - B;
  const max = niceMax(Math.max(...days.map((d) => d.cost), 0.01));
  const ticks = [0, max / 2, max];
  const slot = pw / days.length;
  const bw = Math.max(3, Math.min(14, slot - 2)); // 2px surface gap between bars
  const y = (v: number) => T + ph - (v / max) * ph;
  const total = days.reduce((a, d) => a + d.cost, 0);

  const bar = (x: number, h: number) => {
    if (h <= 0) return "";
    const r = Math.min(4, bw / 2, h);
    const top = T + ph - h;
    return `M${x},${T + ph} V${top + r} Q${x},${top} ${x + r},${top} H${x + bw - r} Q${x + bw},${top} ${x + bw},${top + r} V${T + ph} Z`;
  };

  const h = hover !== null ? days[hover] : null;
  return (
    <div className="chart">
      <div className="muted small">{money(total)} in the last 30 days</div>
      <div className="chart-box">
        <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Spending per day, last 30 days" onMouseLeave={() => setHover(null)}>
          {ticks.map((t) => (
            <g key={t}>
              <line x1={L} x2={W - R} y1={y(t)} y2={y(t)} className={t === 0 ? "axis" : "grid"} />
              <text x={L - 6} y={y(t) + 4} textAnchor="end" className="tick">{t === 0 ? "$0" : `$${t < 1 ? t.toFixed(2) : t.toFixed(t % 1 ? 1 : 0)}`}</text>
            </g>
          ))}
          {days.map((d, i) => {
            const x = L + i * slot + (slot - bw) / 2;
            const hgt = d.cost > 0 ? Math.max(2, (d.cost / max) * ph) : 0;
            return (
              <g key={d.day}>
                <path d={bar(x, hgt)} className={`bar ${hover === i ? "bar-hover" : ""}`} />
                <rect x={L + i * slot} y={T} width={slot} height={ph} fill="transparent" onMouseEnter={() => setHover(i)} />
                {(days.length - 1 - i) % 7 === 0 && (
                  <text x={L + i * slot + slot / 2} y={H - 8} textAnchor="middle" className="tick">{fmtDay(d.day)}</text>
                )}
              </g>
            );
          })}
        </svg>
        {h && hover !== null && (
          <div className="tooltip" style={{ left: `${((L + hover * slot + slot / 2) / W) * 100}%`, top: `${(y(h.cost) / H) * 100}%` }}>
            <div className="small">{fmtDay(h.day, true)}</div>
            <div><b>{money(h.cost)}</b> <span className="muted small">· {h.calls.toLocaleString()} calls</span></div>
          </div>
        )}
      </div>
    </div>
  );
}
