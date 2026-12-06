import type {
  AdminUser, Brief, ChatState, JobPoll, Me, ResearchDetail, ResearchItem, Settings, SystemInfo, Usage, User,
} from "./types";

export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

/** Fired when the server says the session is gone (signed out elsewhere, disabled): App shows sign-in. */
export const SIGNED_OUT = "atlas:signed-out";

async function call<T>(method: string, path: string, body?: unknown): Promise<T> {
  const headers: Record<string, string> = { "X-Atlas": "1" };  // the server refuses changes without it
  if (body !== undefined) headers["Content-Type"] = "application/json";
  const res = await fetch(`/api${path}`, {
    method,
    headers,
    credentials: "same-origin",
    body: body !== undefined ? JSON.stringify(body) : undefined,
  });
  if (res.status === 401 && !path.startsWith("/auth/")) window.dispatchEvent(new Event(SIGNED_OUT));
  if (!res.ok) {
    let msg = res.statusText;
    try {
      const j = await res.json();
      msg = typeof j.detail === "string" ? j.detail
        : Array.isArray(j.detail) ? j.detail.map((d: any) => d.msg).join("; ") : msg;
    } catch { /* not JSON */ }
    throw new ApiError(res.status, msg);
  }
  return res.json() as Promise<T>;
}

export const api = {
  list: () => call<ResearchItem[]>("GET", "/research"),
  create: (b: { topic: string; audience?: string; max_papers?: number | null; fill?: boolean }) =>
    call<{ id: string; job: string }>("POST", "/research", b),
  get: (id: string) => call<ResearchDetail>("GET", `/research/${id}`),
  rename: (id: string, title: string) => call("PATCH", `/research/${id}`, { title }),
  remove: (id: string) => call("DELETE", `/research/${id}`),
  resume: (id: string) => call<{ job: string }>("POST", `/research/${id}/resume`),
  brief: (id: string) => call<Brief>("GET", `/research/${id}/brief`),
  chat: (id: string) => call<ChatState>("GET", `/research/${id}/chat`),
  send: (id: string, message: string) => call<{ job: string }>("POST", `/research/${id}/chat`, { message }),
  restore: (id: string, n: number) => call<{ job: string }>("POST", `/research/${id}/versions/${n}`),
  job: (jid: string, after = 0) => call<JobPoll>("GET", `/jobs/${jid}?after=${after}`),
  stop: (jid: string) => call("POST", `/jobs/${jid}/stop`),
  usage: () => call<Usage>("GET", "/usage"),
  settings: () => call<Settings>("GET", "/settings"),
  saveSettings: (s: Omit<Settings, "roles" | "prices">) => call<Settings>("PUT", "/settings", s),
  system: () => call<SystemInfo>("GET", "/system"),
  me: () => call<Me>("GET", "/me"),
  // accounts
  authMe: () => call<{ user: User | null; signup_open: boolean }>("GET", "/auth/me"),
  signup: (email: string, name: string, password: string) =>
    call<{ message: string }>("POST", "/auth/signup", { email, name, password }),
  verify: (token: string) => call<{ status: string; role: string }>("POST", "/auth/verify", { token }),
  login: (email: string, password: string) => call<{ user: User }>("POST", "/auth/login", { email, password }),
  logout: () => call("POST", "/auth/logout"),
  forgot: (email: string) => call<{ message: string }>("POST", "/auth/forgot", { email }),
  reset: (token: string, password: string) => call<{ message: string }>("POST", "/auth/reset", { token, password }),
  // admin
  users: () => call<{ users: AdminUser[]; default_limit_usd: number | null }>("GET", "/admin/users"),
  setStatus: (id: string, status: "approved" | "rejected" | "disabled") =>
    call<{ user: User }>("POST", `/admin/users/${id}/status`, { status }),
  setLimit: (id: string, daily_limit_usd: number | null) =>
    call<{ user: User }>("PATCH", `/admin/users/${id}`, { daily_limit_usd }),
};

export const pageUrl = (id: string, bust: number) => `/api/research/${id}/page?v=${bust}`;

export function money(v: number | null | undefined, digits = 2): string {
  if (v === null || v === undefined) return "–";
  if (v > 0 && v < 0.01) return "<$0.01";
  return `$${v.toFixed(digits)}`;
}

export function ago(iso: string | null | undefined): string {
  if (!iso) return "";
  const s = (Date.now() - new Date(iso).getTime()) / 1000;
  if (s < 60) return "just now";
  if (s < 3600) return `${Math.floor(s / 60)} min ago`;
  if (s < 86400) return `${Math.floor(s / 3600)} h ago`;
  return new Date(iso).toLocaleDateString(undefined, { day: "numeric", month: "short" });
}
