"""
The API's own tables, kept in the shop database next to the customers they point at:

  api_users          who can sign in: a customer (tied to one customer id) or a staff member. Only a password HASH is stored.
  api_conversations  one row per conversation: who owns it, and whether it is waiting for the customer or for staff
  api_approvals      the staff queue: every refund waiting for (or already given) a staff decision, and WHO decided
"""
import json
from datetime import datetime, timezone

from shopdesk.api.auth import MIN_PASSWORD_CHARS, ROLES, USERNAME_RE, hash_password

SCHEMA = """
CREATE TABLE IF NOT EXISTS api_users (
    username      TEXT PRIMARY KEY,
    role          TEXT NOT NULL CHECK (role IN ('customer', 'staff')),
    customer_id   INTEGER REFERENCES customers(id),
    password_hash TEXT NOT NULL,
    created_at    TEXT NOT NULL,
    CHECK ((role = 'customer' AND customer_id IS NOT NULL) OR (role = 'staff' AND customer_id IS NULL))
);
CREATE TABLE IF NOT EXISTS api_conversations (
    id          TEXT PRIMARY KEY,
    customer_id INTEGER NOT NULL REFERENCES customers(id),
    status      TEXT NOT NULL CHECK (status IN ('idle', 'awaiting_customer', 'awaiting_staff')),
    last_text   TEXT NOT NULL DEFAULT '',
    updated_at  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS api_approvals (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id TEXT NOT NULL REFERENCES api_conversations(id),
    customer_id     INTEGER NOT NULL,
    order_id        INTEGER NOT NULL,
    amount_cents    INTEGER NOT NULL,
    detail          TEXT NOT NULL,
    status          TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'deciding', 'approved', 'declined')),
    requested_at    TEXT NOT NULL,
    decided_by      TEXT,
    decided_at      TEXT
);
"""


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def init_tables(conn) -> None:
    conn.executescript(SCHEMA)
    conn.commit()


# ---------- users ----------

def create_user(conn, username: str, role: str, password: str, customer_id: int | None = None, *, replace: bool = False) -> None:
    if not USERNAME_RE.match(username):
        raise ValueError("a username is 2 to 40 characters: lower-case letters, digits, dot, dash or underscore, starting with a letter or digit")
    if role not in ROLES:
        raise ValueError(f"role must be one of {ROLES}")
    if len(password) < MIN_PASSWORD_CHARS:
        raise ValueError(f"the password must be at least {MIN_PASSWORD_CHARS} characters")
    if role == "customer" and customer_id is None:
        raise ValueError("a customer user needs a customer id")
    if role == "staff" and customer_id is not None:
        raise ValueError("a staff user has no customer id")
    if role == "customer" and conn.execute("SELECT 1 FROM customers WHERE id = ?", (customer_id,)).fetchone() is None:
        raise ValueError(f"there is no customer {customer_id}")
    exists = conn.execute("SELECT 1 FROM api_users WHERE username = ?", (username,)).fetchone() is not None
    if exists and not replace:
        raise ValueError(f"the user '{username}' already exists (use --reset-password to change the password)")
    conn.execute("INSERT OR REPLACE INTO api_users (username, role, customer_id, password_hash, created_at) VALUES (?, ?, ?, ?, ?)",
                 (username, role, customer_id, hash_password(password), now_iso()))
    conn.commit()


def get_user(conn, username: str):
    return conn.execute("SELECT * FROM api_users WHERE username = ?", (username,)).fetchone()


# ---------- conversations ----------

def get_conversation(conn, conversation_id: str):
    return conn.execute("SELECT * FROM api_conversations WHERE id = ?", (conversation_id,)).fetchone()


def new_conversation(conn, conversation_id: str, customer_id: int) -> None:
    conn.execute("INSERT INTO api_conversations (id, customer_id, status, last_text, updated_at) VALUES (?, ?, 'idle', '', ?)",
                 (conversation_id, customer_id, now_iso()))
    conn.commit()


def set_conversation(conn, conversation_id: str, status: str, last_text: str = "") -> None:
    conn.execute("UPDATE api_conversations SET status = ?, last_text = ?, updated_at = ? WHERE id = ?",
                 (status, last_text, now_iso(), conversation_id))
    conn.commit()


# ---------- the staff queue ----------

def add_approval(conn, conversation_id: str, customer_id: int, shown: dict) -> int:
    cursor = conn.execute(
        "INSERT INTO api_approvals (conversation_id, customer_id, order_id, amount_cents, detail, requested_at) VALUES (?, ?, ?, ?, ?, ?)",
        (conversation_id, customer_id, shown["order_id"], shown["amount_cents"], json.dumps(shown, default=str), now_iso()))
    conn.commit()
    return cursor.lastrowid


def get_approval(conn, approval_id: int):
    return conn.execute("SELECT * FROM api_approvals WHERE id = ?", (approval_id,)).fetchone()


def pending_approvals(conn) -> list:
    return conn.execute("SELECT * FROM api_approvals WHERE status = 'pending' ORDER BY id").fetchall()


def claim_approval(conn, approval_id: int) -> bool:
    """Take a pending approval for deciding. Only ONE caller can win, so two staff clicking at once cannot both approve."""
    cursor = conn.execute("UPDATE api_approvals SET status = 'deciding' WHERE id = ? AND status = 'pending'", (approval_id,))
    conn.commit()
    return cursor.rowcount == 1


def release_approval(conn, approval_id: int) -> None:
    conn.execute("UPDATE api_approvals SET status = 'pending' WHERE id = ? AND status = 'deciding'", (approval_id,))
    conn.commit()


def finish_approval(conn, approval_id: int, approved: bool, decided_by: str) -> None:
    conn.execute("UPDATE api_approvals SET status = ?, decided_by = ?, decided_at = ? WHERE id = ?",
                 ("approved" if approved else "declined", decided_by, now_iso(), approval_id))
    conn.commit()
