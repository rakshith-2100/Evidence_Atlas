import { useEffect, useState } from "react";
import { ago, api, money } from "../api";
import type { AdminUser } from "../types";
import type { Toast } from "../App";
import Modal from "./Modal";
import { Spinner } from "./Icons";

const STATUS_LABEL: Record<string, string> = {
  unverified: "Email not confirmed", pending: "Waiting for you", approved: "Approved", rejected: "Rejected",
  disabled: "Disabled",
};

/** Users: approve or reject requests, disable or enable accounts, set a daily limit per user. */
export default function AdminDialog({ focus, onClose, onChanged, onToast }: {
  focus: string | null;          // a user id from the approval email (/admin?user=<id>)
  onClose: () => void;
  onChanged: () => void;
  onToast: (t: Toast) => void;
}) {
  const [users, setUsers] = useState<AdminUser[] | null>(null);
  const [defaultLimit, setDefaultLimit] = useState<number | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState("");

  const load = () => api.users().then((r) => { setUsers(r.users); setDefaultLimit(r.default_limit_usd); })
    .catch((e) => setError(e.message));
  useEffect(() => { load(); }, []);

  useEffect(() => {
    if (!focus || !users) return;
    document.getElementById(`user-${focus}`)?.scrollIntoView({ block: "center" });
  }, [focus, users]);

  const act = async (u: AdminUser, status: "approved" | "rejected" | "disabled") => {
    if (status === "rejected" && !window.confirm(`Reject ${u.name} (${u.email})? They get an email saying so.`)) return;
    if (status === "disabled" && !window.confirm(`Disable ${u.name}? They are signed out at once.`)) return;
    setBusy(u.id);
    try {
      await api.setStatus(u.id, status);
      onToast({ text: status === "approved" ? `${u.name} can use the app now${u.status === "pending" ? "; they got an email" : ""}.`
        : status === "rejected" ? `${u.name} was rejected.` : `${u.name} is disabled.` });
      await load();
      onChanged();
    } catch (e: any) {
      onToast({ text: e.message, kind: "error" });
    } finally {
      setBusy(null);
    }
  };

  const saveLimit = async (u: AdminUser, raw: string) => {
    const v = raw.trim() === "" ? null : Number(raw);
    if (v !== null && (Number.isNaN(v) || v < 0)) return onToast({ text: "Enter an amount in USD, or leave it empty for the default.", kind: "error" });
    if (v === u.daily_limit_usd) return;
    try {
      await api.setLimit(u.id, v);
      await load();
    } catch (e: any) {
      onToast({ text: e.message, kind: "error" });
    }
  };

  const pending = users?.filter((u) => u.status === "pending").length ?? 0;

  return (
    <Modal title="Users" onClose={onClose} wide>
      {error && <div className="form-error">{error}</div>}
      {!users ? <div className="center-fill"><Spinner /></div> : (
        <div className="admin">
          <p className="muted small">
            {pending ? `${pending} waiting for approval. ` : "No requests waiting. "}
            People request access on the sign-in page and confirm their email; you then get an email and approve
            them here. Each user sees only their own research. Daily limit: empty means the default
            ({money(defaultLimit)}, in Settings → Limits).
          </p>
          <div className="table-wrap">
            <table className="table admin-table">
              <thead>
                <tr><th>User</th><th>Status</th><th className="num">Research</th><th className="num">Today</th>
                  <th className="num">Total</th><th>Daily limit</th><th /></tr>
              </thead>
              <tbody>
                {users.map((u) => (
                  <tr key={u.id} id={`user-${u.id}`} className={u.id === focus ? "row-focus" : ""}>
                    <td>
                      <div>{u.name}{u.role === "admin" && <span className="badge">admin</span>}</div>
                      <div className="muted small">{u.email}</div>
                      <div className="muted small">joined {ago(u.created_at)}{u.last_login ? ` · last sign-in ${ago(u.last_login)}` : ""}</div>
                    </td>
                    <td><span className={`status status-${u.status}`}>{STATUS_LABEL[u.status] || u.status}</span></td>
                    <td className="num">{u.research}</td>
                    <td className="num">{money(u.spent_today)}</td>
                    <td className="num">{money(u.spent_all)}</td>
                    <td>
                      {u.role === "admin" ? <span className="muted small">app limits</span> : (
                        <input className="limit-input" type="number" min={0} step={0.25}
                          defaultValue={u.daily_limit_usd ?? ""} placeholder={defaultLimit !== null ? String(defaultLimit) : "none"}
                          aria-label={`Daily limit for ${u.name}`}
                          onBlur={(e) => saveLimit(u, e.target.value)}
                          onKeyDown={(e) => e.key === "Enter" && (e.target as HTMLInputElement).blur()} />
                      )}
                    </td>
                    <td className="admin-actions">
                      {busy === u.id ? <Spinner /> : u.role === "admin" ? null : (
                        <>
                          {u.status === "pending" && <button className="btn btn-primary btn-sm" onClick={() => act(u, "approved")}>Approve</button>}
                          {u.status === "pending" && <button className="btn btn-ghost btn-sm" onClick={() => act(u, "rejected")}>Reject</button>}
                          {u.status === "approved" && <button className="btn btn-ghost btn-sm" onClick={() => act(u, "disabled")}>Disable</button>}
                          {(u.status === "disabled" || u.status === "rejected") && <button className="btn btn-ghost btn-sm" onClick={() => act(u, "approved")}>Enable</button>}
                        </>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </Modal>
  );
}
