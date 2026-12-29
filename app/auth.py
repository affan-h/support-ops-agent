"""Password logins and server-side sessions for customers and staff.

A login gives the browser a random token in an HttpOnly cookie; the database keeps only the
token's hash. Customers and staff have separate cookies and separate checks, so a customer's
login never opens the staff console. Who the customer is comes from here, never from a request
body or from the model.
"""

import hashlib
import hmac
import secrets
import time
from functools import lru_cache

from . import config
from .db import CUSTOMERS, STAFF, Store, audit, transaction

SCRYPT_N = 2**14  # hashing cost; stored in each hash, so it can be raised later
MAX_FAILURES = 5  # per account...
FAILURE_WINDOW_S = 60  # ...in this many seconds


class TooManyAttempts(Exception):
    pass


def hash_password(password: str, salt: bytes | None = None, n: int | None = None) -> str:
    salt, n = salt or secrets.token_bytes(16), n or SCRYPT_N
    return f"{n}${salt.hex()}${hashlib.scrypt(password.encode(), salt=salt, n=n, r=8, p=1).hex()}"


def _matches(password: str, stored: str) -> bool:
    n, salt, _ = stored.split("$")
    return hmac.compare_digest(hash_password(password, bytes.fromhex(salt), int(n)), stored)


_DUMMY = hash_password("no such account")  # so an unknown email takes as long as a wrong password


@lru_cache
def _demo_hash(password: str) -> str:
    """The sample accounts share one published password, so one slow hash serves them all."""
    return hash_password(password)


def seed_demo_logins(conn: Store) -> None:
    if conn.execute("SELECT 1 FROM logins LIMIT 1").fetchone():
        return
    rows = [("customer", c[0], c[2], _demo_hash(config.DEMO_PASSWORD)) for c in CUSTOMERS]
    rows += [("staff", s[0], s[2], _demo_hash(config.DEMO_PASSWORD)) for s in STAFF]
    with transaction(conn):
        conn.executemany("INSERT OR IGNORE INTO logins VALUES (?, ?, ?, ?)", rows)


def _digest(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def login(conn: Store, role: str, email: str, password: str) -> str | None:
    """Returns a session token, or None if the email or password is wrong."""
    email, now = email.strip().lower(), time.time()
    failures = conn.login_failures
    recent = failures[(role, email)] = [t for t in failures[(role, email)] if now - t < FAILURE_WINDOW_S]
    if len(recent) >= MAX_FAILURES:
        raise TooManyAttempts
    with conn.lock:
        row = conn.execute("SELECT * FROM logins WHERE role = ? AND email = ?", (role, email)).fetchone()
    ok = _matches(password, row["password_hash"] if row else _DUMMY) and row is not None
    token = secrets.token_urlsafe(32)
    with transaction(conn):
        if ok:
            conn.execute("DELETE FROM web_sessions WHERE expires_at < ?", (now,))
            conn.execute("INSERT INTO web_sessions VALUES (?, ?, ?, ?)",
                         (_digest(token), role, row["subject_id"], now + config.SESSION_HOURS * 3600))
        if role == "staff":
            audit(conn, f"staff:{row['subject_id']}" if row else "system", "staff_login",
                  input={"email": email[:200]}, outcome="ok" if ok else "error",
                  detail={} if ok else {"message": "Wrong email or password."})
    if not ok:
        recent.append(now)
        return None
    failures.pop((role, email), None)
    return token


def subject(conn: Store, role: str, token: str | None) -> str | None:
    """The customer or staff id behind a token, or None."""
    if not token:
        return None
    with conn.lock:
        row = conn.execute("SELECT subject_id FROM web_sessions WHERE token_hash = ? AND role = ? AND expires_at > ?",
                           (_digest(token), role, time.time())).fetchone()
    return row["subject_id"] if row else None


def logout(conn: Store, token: str | None) -> None:
    if token:
        with transaction(conn):
            conn.execute("DELETE FROM web_sessions WHERE token_hash = ?", (_digest(token),))
