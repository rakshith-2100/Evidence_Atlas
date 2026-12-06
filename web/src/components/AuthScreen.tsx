import { useEffect, useRef, useState } from "react";
import { api } from "../api";
import type { User } from "../types";
import { Logo, Spinner } from "./Icons";

type Mode = "login" | "signup" | "forgot" | "reset" | "verify" | "done";

/** Sign in, sign up, confirm email (/verify?token=), forgot and reset password (/reset?token=), and the
 *  "waiting for approval" screen for a signed-in account the admin has not approved yet. */
export default function AuthScreen({ user, signupOpen, onSignedIn }: {
  user: User | null;               // signed in but not approved (pending)
  signupOpen: boolean;
  onSignedIn: () => void;
}) {
  const path = window.location.pathname;
  const token = new URLSearchParams(window.location.search).get("token") || "";
  const [mode, setMode] = useState<Mode>(path === "/verify" && token ? "verify" : path === "/reset" && token ? "reset" : "login");
  const [email, setEmail] = useState("");
  const [name, setName] = useState("");
  const [password, setPassword] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [note, setNote] = useState("");
  const verified = useRef(false);

  const home = () => window.history.replaceState(null, "", "/");
  const go = (m: Mode) => { setMode(m); setError(""); setNote(""); };

  // Opening the confirmation link confirms the email (once; React may run effects twice in development).
  useEffect(() => {
    if (mode !== "verify" || verified.current) return;
    verified.current = true;
    api.verify(token)
      .then((r) => {
        home();
        setNote(r.status === "approved"
          ? "Email confirmed. You are the admin: sign in."
          : "Email confirmed. The admin has been asked to approve your account; you'll get an email when they do.");
        setMode(r.status === "approved" ? "login" : "done");
      })
      .catch((e) => { home(); setError(e.message); setMode("login"); });
  }, [mode, token]);

  const submit = async (e: React.FormEvent) => {
    e.preventDefault();
    setBusy(true);
    setError("");
    setNote("");
    try {
      if (mode === "login") {
        await api.login(email, password);
        onSignedIn();
      } else if (mode === "signup") {
        const r = await api.signup(email, name, password);
        setNote(r.message);
        setMode("done");
      } else if (mode === "forgot") {
        const r = await api.forgot(email);
        setNote(r.message);
        setMode("done");
      } else if (mode === "reset") {
        const r = await api.reset(token, password);
        home();
        setPassword("");
        setNote(r.message);
        setMode("login");
      }
    } catch (err: any) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  };

  const signOut = async () => {
    await api.logout().catch(() => {});
    onSignedIn();
  };

  if (user && user.status === "pending") {
    return (
      <Shell>
        <h1>Waiting for approval</h1>
        <p className="muted">
          Thanks, {user.name}. Your email is confirmed and the admin has been notified. You'll get an email at{" "}
          <b>{user.email}</b> once your account is approved; then reload this page.
        </p>
        <div className="auth-actions">
          <button className="btn btn-ghost" onClick={() => window.location.reload()}>Check again</button>
          <button className="btn btn-ghost" onClick={signOut}>Sign out</button>
        </div>
      </Shell>
    );
  }

  const titles: Record<Mode, string> = {
    login: "Sign in", signup: "Request access", forgot: "Reset your password", reset: "Choose a new password",
    verify: "Confirming your email…", done: "Check your inbox",
  };

  return (
    <Shell>
      <h1>{titles[mode]}</h1>
      {mode === "signup" && (
        <p className="muted small">
          New accounts are approved by the admin. Confirm your email first; the admin then gets a request.
        </p>
      )}
      {note && <div className="auth-note" role="status">{note}</div>}
      {error && <div className="form-error auth-error" role="alert">{error}</div>}

      {mode === "verify" && <div className="center-fill"><Spinner /></div>}

      {mode === "done" && (
        <button className="btn btn-ghost auth-wide" onClick={() => go("login")}>Back to sign in</button>
      )}

      {(mode === "login" || mode === "signup" || mode === "forgot" || mode === "reset") && (
        <form className="auth-form" onSubmit={submit}>
          {mode === "signup" && (
            <label>Name<input value={name} onChange={(e) => setName(e.target.value)} autoComplete="name" required maxLength={80} /></label>
          )}
          {mode !== "reset" && (
            <label>Email<input type="email" value={email} onChange={(e) => setEmail(e.target.value)} autoComplete="email"
              required autoFocus maxLength={200} /></label>
          )}
          {mode !== "forgot" && (
            <label>
              {mode === "reset" ? "New password" : "Password"}
              <input type="password" value={password} onChange={(e) => setPassword(e.target.value)} required
                minLength={mode === "login" ? undefined : 8} maxLength={200} autoFocus={mode === "reset"}
                autoComplete={mode === "login" ? "current-password" : "new-password"} />
              {mode !== "login" && <span className="muted small">At least 8 characters.</span>}
            </label>
          )}
          <button className="btn btn-primary auth-wide" disabled={busy}>
            {busy ? <Spinner /> : null}
            {{ login: "Sign in", signup: "Sign up", forgot: "Send reset link", reset: "Set password" }[mode]}
          </button>
        </form>
      )}

      <div className="auth-links small">
        {mode === "login" && (
          <>
            <button className="link" onClick={() => go("forgot")}>Forgot password?</button>
            {signupOpen && <span>New here? <button className="link" onClick={() => go("signup")}>Request access</button></span>}
          </>
        )}
        {(mode === "signup" || mode === "forgot" || mode === "reset") && (
          <button className="link" onClick={() => { home(); go("login"); }}>Back to sign in</button>
        )}
      </div>
    </Shell>
  );
}

function Shell({ children }: { children: React.ReactNode }) {
  return (
    <div className="auth">
      <div className="auth-card">
        <div className="auth-brand"><Logo size={26} /> Evidence Atlas</div>
        {children}
      </div>
    </div>
  );
}
