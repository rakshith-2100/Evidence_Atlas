"""Accounts: sign-up with email confirmation, approval by the admin, sessions, password reset.

  sign up      -> status unverified; a confirmation link goes to the address
  confirm      -> the admin address (ADMIN_EMAIL) becomes admin at once; anyone else becomes pending and
                  the admin gets an email with a link to the Admin page (approval happens there, signed in,
                  never by just opening a link, so a mail scanner cannot approve anyone)
  approve      -> status approved; the user gets a "you're in" email
Passwords are hashed with scrypt (standard library). A session is a random token in an HttpOnly cookie;
only its SHA-256 is stored. Configuration comes from .env or the environment and is never printed:
ADMIN_EMAIL, PUBLIC_URL, SMTP_HOST, SMTP_PORT, SMTP_USER, SMTP_PASSWORD, SMTP_FROM.
Without SMTP settings, mails are written to the server console instead (fine on your own machine).
"""
from __future__ import annotations

import hashlib
import hmac
import os
import re
import secrets
import smtplib
import sys
import threading
import time
import uuid
from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage

from app.config import ROOT, read_env_file
from server.db import DB, now

SESSION_COOKIE = "atlas_session"
SESSION_DAYS = 30
VERIFY_HOURS = 48
RESET_HOURS = 1
MIN_PASSWORD = 8
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


class AuthError(Exception):
    def __init__(self, message: str, code: int = 400):
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class AuthConfig:
    admin_email: str
    public_url: str
    smtp_host: str = ""
    smtp_port: int = 587
    smtp_user: str = ""
    smtp_password: str = ""
    smtp_from: str = ""
    outbox_only: bool = False  # tests: never send, only record

    @property
    def secure_cookie(self) -> bool:
        return self.public_url.startswith("https://")

    @property
    def can_send(self) -> bool:
        return bool(self.smtp_host and self.smtp_user and self.smtp_password) and not self.outbox_only


def load_config(port: int = 8000) -> AuthConfig:
    env = {**read_env_file(ROOT / ".env"), **os.environ}
    return AuthConfig(
        admin_email=env.get("ADMIN_EMAIL", "").strip().lower(),
        public_url=(env.get("PUBLIC_URL") or f"http://127.0.0.1:{port}").rstrip("/"),
        smtp_host=env.get("SMTP_HOST", ""),
        smtp_port=int(env.get("SMTP_PORT") or 587),
        smtp_user=env.get("SMTP_USER", ""),
        smtp_password=env.get("SMTP_PASSWORD", ""),
        smtp_from=env.get("SMTP_FROM") or env.get("SMTP_USER", ""),
        outbox_only=env.get("ATLAS_MAIL") == "outbox",
    )


# ------------------------------------------------------------------ passwords and tokens

def hash_password(password: str) -> str:
    salt = os.urandom(16)
    h = hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=1, dklen=32)
    return f"scrypt$16384$8$1${salt.hex()}${h.hex()}"


def check_password(password: str, stored: str) -> bool:
    try:
        _, n, r, p, salt, h = stored.split("$")
        got = hashlib.scrypt(password.encode(), salt=bytes.fromhex(salt), n=int(n), r=int(r), p=int(p), dklen=32)
        return hmac.compare_digest(got.hex(), h)
    except (ValueError, TypeError):
        return False


def _sha(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def _later(**kw) -> str:
    return (datetime.now(timezone.utc) + timedelta(**kw)).isoformat(timespec="seconds")


# ------------------------------------------------------------------ mail

class Mailer:
    """Sends in a background thread, so a slow mail server never holds up a request."""

    def __init__(self, cfg: AuthConfig):
        self.cfg = cfg
        self.sent: deque[dict] = deque(maxlen=50)  # the latest mails, for tests and the console

    def send(self, to: str, subject: str, text: str) -> None:
        mail = {"to": to, "subject": subject, "text": text, "at": now()}
        self.sent.append(mail)
        if not self.cfg.can_send:
            if not self.cfg.outbox_only:
                print(f"\n[mail not sent: SMTP is not configured]\nTo: {to}\nSubject: {subject}\n\n{text}\n",
                      file=sys.__stdout__, flush=True)
            return
        threading.Thread(target=self._smtp, args=(to, subject, text), daemon=True).start()

    def _smtp(self, to: str, subject: str, text: str) -> None:
        msg = EmailMessage()
        msg["From"] = f"Evidence Atlas <{self.cfg.smtp_from}>"
        msg["To"] = to
        msg["Subject"] = subject
        msg.set_content(text)
        try:
            with smtplib.SMTP(self.cfg.smtp_host, self.cfg.smtp_port, timeout=20) as s:
                s.starttls()
                s.login(self.cfg.smtp_user, self.cfg.smtp_password)
                s.send_message(msg)
        except Exception as e:  # noqa: BLE001  logged without any credentials
            print(f"[mail to {to} failed: {type(e).__name__}]", file=sys.__stdout__, flush=True)


class RateLimit:
    """At most n attempts per key in a sliding window (password guessing, sign-up floods)."""

    def __init__(self, n: int, seconds: int):
        self.n, self.seconds = n, seconds
        self.hits: dict[str, deque] = defaultdict(deque)
        self.lock = threading.Lock()

    def check(self, key: str) -> None:
        t = time.monotonic()
        with self.lock:
            q = self.hits[key]
            while q and t - q[0] > self.seconds:
                q.popleft()
            if len(q) >= self.n:
                raise AuthError("Too many attempts. Wait a few minutes and try again.", 429)
            q.append(t)


# ------------------------------------------------------------------ the accounts service

class Accounts:
    def __init__(self, db: DB, cfg: AuthConfig, mailer: Mailer | None = None):
        self.db, self.cfg = db, cfg
        self.mailer = mailer or Mailer(cfg)
        self.attempts = RateLimit(10, 15 * 60)

    # ---------------------------------------------------------- lookups
    def user(self, uid: str) -> dict | None:
        return self.db.one("select * from users where id = ?", (uid,))

    def _get(self, uid: str) -> dict:
        u = self.user(uid)
        if not u:
            raise AuthError("No such user.", 404)
        return u

    def by_email(self, email: str) -> dict | None:
        return self.db.one("select * from users where email = ?", (email.strip().lower(),))

    @staticmethod
    def public(u: dict) -> dict:
        return {k: u[k] for k in ("id", "email", "name", "status", "role", "daily_limit_usd", "created_at",
                                  "approved_at", "last_login")}

    def _token(self, uid: str, kind: str, hours: int) -> str:
        self.db.run("delete from tokens where user_id = ? and kind = ?", (uid, kind))
        token = secrets.token_urlsafe(32)
        self.db.run("insert into tokens(token_hash, user_id, kind, expires_at) values (?, ?, ?, ?)",
                    (_sha(token), uid, kind, _later(hours=hours)))
        return token

    def _use_token(self, token: str, kind: str) -> dict:
        row = self.db.one("select * from tokens where token_hash = ? and kind = ?", (_sha(token or ""), kind))
        if not row or row["expires_at"] < now():
            raise AuthError("This link is invalid or has expired. Ask for a new one.")
        self.db.run("delete from tokens where token_hash = ?", (row["token_hash"],))
        u = self.user(row["user_id"])
        if not u:
            raise AuthError("This account no longer exists.")
        return u

    # ---------------------------------------------------------- sign-up and confirmation
    def signup(self, email: str, name: str, password: str, ip: str = "") -> None:
        """Always answers the same way, so the form does not reveal which addresses have accounts."""
        self.attempts.check(f"signup:{ip}")
        email, name = email.strip().lower(), name.strip()
        if not EMAIL_RE.match(email) or len(email) > 200:
            raise AuthError("Enter a valid email address.")
        if not name or len(name) > 80:
            raise AuthError("Enter your name.")
        if len(password) < MIN_PASSWORD:
            raise AuthError(f"Use a password of at least {MIN_PASSWORD} characters.")
        if not self.cfg.admin_email:
            raise AuthError("Sign-up is closed: the server has no admin address (ADMIN_EMAIL) configured.", 503)
        u = self.by_email(email)
        if u is None:
            uid = uuid.uuid4().hex[:12]
            self.db.run("insert into users(id, email, name, password_hash, status, created_at) "
                        "values (?, ?, ?, ?, 'unverified', ?)", (uid, email, name, hash_password(password), now()))
            u = self._get(uid)
        elif u["status"] != "unverified":
            return  # an account exists already; nothing is sent, and the answer looks the same
        else:  # signed up again before confirming: the latest name and password count
            self.db.run("update users set name = ?, password_hash = ? where id = ?",
                        (name, hash_password(password), u["id"]))
            u = self._get(u["id"])
        self._send_verify(u)

    def _send_verify(self, u: dict) -> None:
        token = self._token(u["id"], "verify", VERIFY_HOURS)
        self.mailer.send(u["email"], "Confirm your email for Evidence Atlas",
                         f"Hello {u['name']},\n\nConfirm your email address to finish signing up:\n"
                         f"{self.cfg.public_url}/verify?token={token}\n\n"
                         f"The link works for {VERIFY_HOURS} hours. If you did not sign up, ignore this mail.\n")

    def verify(self, token: str) -> dict:
        u = self._use_token(token, "verify")
        if u["status"] != "unverified":
            return self.public(u)
        if u["email"] == self.cfg.admin_email:
            self.db.run("update users set status = 'approved', role = 'admin', verified_at = ?, approved_at = ? "
                        "where id = ?", (now(), now(), u["id"]))
        else:
            self.db.run("update users set status = 'pending', verified_at = ? where id = ?", (now(), u["id"]))
            self.mailer.send(self.cfg.admin_email, f"New user waiting for approval: {u['name']}",
                             f"{u['name']} <{u['email']}> confirmed their email and asks for access to "
                             f"Evidence Atlas.\n\nApprove or reject them on the Admin page (sign in first):\n"
                             f"{self.cfg.public_url}/admin?user={u['id']}\n")
        return self.public(self._get(u["id"]))

    # ---------------------------------------------------------- approval (admin)
    def set_status(self, uid: str, status: str) -> dict:
        u = self.user(uid)
        if not u:
            raise AuthError("No such user.", 404)
        if u["role"] == "admin":
            raise AuthError("The admin account cannot be changed here.")
        if status == "approved" and u["status"] == "unverified":
            raise AuthError("This user has not confirmed their email yet.")
        stamp = now() if status == "approved" else u["approved_at"]
        self.db.run("update users set status = ?, approved_at = ? where id = ?", (status, stamp, uid))
        if status in ("rejected", "disabled"):
            self.db.run("delete from sessions where user_id = ?", (uid,))
        if status == "approved" and u["status"] == "pending":
            self.mailer.send(u["email"], "You're approved for Evidence Atlas",
                             f"Hello {u['name']},\n\nYour access was approved. Sign in here:\n{self.cfg.public_url}/\n")
        elif status == "rejected" and u["status"] == "pending":
            self.mailer.send(u["email"], "Your Evidence Atlas request",
                             f"Hello {u['name']},\n\nYour request for access was not approved.\n")
        return self.public(self._get(uid))

    def set_limit(self, uid: str, limit: float | None) -> dict:
        if not self.user(uid):
            raise AuthError("No such user.", 404)
        self.db.run("update users set daily_limit_usd = ? where id = ?", (limit, uid))
        return self.public(self._get(uid))

    # ---------------------------------------------------------- sessions
    def login(self, email: str, password: str, ip: str = "") -> tuple[str, dict]:
        self.attempts.check(f"login:{ip}")
        self.attempts.check(f"login:{email.strip().lower()}")
        u = self.by_email(email)
        if not u or not check_password(password, u["password_hash"]):
            raise AuthError("Wrong email or password.", 401)
        if u["status"] == "unverified":
            self._send_verify(u)
            raise AuthError("Confirm your email first: we sent you a new link.", 403)
        if u["status"] in ("rejected", "disabled"):
            raise AuthError("This account does not have access.", 403)
        if u["email"] == self.cfg.admin_email and u["role"] != "admin" and u["status"] == "approved":
            self.db.run("update users set role = 'admin' where id = ?", (u["id"],))
        token = secrets.token_urlsafe(32)
        self.db.run("insert into sessions(token_hash, user_id, created_at, expires_at) values (?, ?, ?, ?)",
                    (_sha(token), u["id"], now(), _later(days=SESSION_DAYS)))
        self.db.run("update users set last_login = ? where id = ?", (now(), u["id"]))
        self.db.run("delete from sessions where expires_at < ?", (now(),))
        return token, self.public(self._get(u["id"]))

    def session_user(self, token: str | None) -> dict | None:
        if not token:
            return None
        return self.db.one("select u.* from sessions s join users u on u.id = s.user_id "
                           "where s.token_hash = ? and s.expires_at > ?", (_sha(token), now()))

    def logout(self, token: str | None) -> None:
        if token:
            self.db.run("delete from sessions where token_hash = ?", (_sha(token),))

    # ---------------------------------------------------------- password reset
    def forgot(self, email: str, ip: str = "") -> None:
        self.attempts.check(f"forgot:{ip}")
        u = self.by_email(email)
        if not u or u["status"] in ("unverified", "rejected", "disabled"):
            return  # same answer either way
        token = self._token(u["id"], "reset", RESET_HOURS)
        self.mailer.send(u["email"], "Reset your Evidence Atlas password",
                         f"Hello {u['name']},\n\nSet a new password here (the link works for {RESET_HOURS} hour):\n"
                         f"{self.cfg.public_url}/reset?token={token}\n\nIf you did not ask for this, ignore this mail.\n")

    def reset(self, token: str, password: str) -> None:
        if len(password) < MIN_PASSWORD:
            raise AuthError(f"Use a password of at least {MIN_PASSWORD} characters.")
        u = self._use_token(token, "reset")
        self.db.run("update users set password_hash = ? where id = ?", (hash_password(password), u["id"]))
        self.db.run("delete from sessions where user_id = ?", (u["id"],))  # sign out everywhere
