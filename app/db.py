"""A small SQLite "store backend": customers, orders, refunds, approvals, tickets, audit log.

Every tool the agent uses reads and writes these tables, so after a conversation you can
inspect the database to see what *actually* happened. The evals grade the agent on that.

Two rules keep the data safe:
- All writes go through transaction(), which takes SQLite's write lock up front (BEGIN
  IMMEDIATE). A read-check-write sequence such as "refunded so far, then insert refund"
  can't interleave with another thread or another process.
- The schema backs up the code: a refund on a delivered order must point to an approval, an
  approval can be paid once, an order can have one cancellation refund, and audit_log rows
  can't be updated or deleted.
"""

import hashlib
import json
import sqlite3
import threading
import time
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path

from . import policy

SCHEMA_VERSION = 3
SCHEMA = [
    """CREATE TABLE customers (
        id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        email TEXT NOT NULL UNIQUE
    )""",
    """CREATE TABLE staff (
        id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        email TEXT NOT NULL UNIQUE
    )""",
    """CREATE TABLE logins (
        role TEXT NOT NULL CHECK (role IN ('customer', 'staff')),
        subject_id TEXT NOT NULL,
        email TEXT NOT NULL,
        password_hash TEXT NOT NULL,
        PRIMARY KEY (role, email)
    )""",
    """CREATE TABLE web_sessions (
        token_hash TEXT PRIMARY KEY,
        role TEXT NOT NULL,
        subject_id TEXT NOT NULL,
        expires_at REAL NOT NULL
    )""",
    """CREATE TABLE orders (
        id TEXT PRIMARY KEY,
        customer_id TEXT NOT NULL REFERENCES customers(id),
        status TEXT NOT NULL CHECK (status IN
            ('placed', 'processing', 'shipped', 'out_for_delivery', 'delivered', 'cancelled')),
        items TEXT NOT NULL,             -- JSON list of {name, qty, price}
        total REAL NOT NULL,
        payment_method TEXT NOT NULL,
        placed_on TEXT NOT NULL,
        expected_delivery TEXT,
        delivered_on TEXT,
        address TEXT NOT NULL,
        reschedule_count INTEGER NOT NULL DEFAULT 0
    )""",
    """CREATE TABLE approvals (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        order_id TEXT NOT NULL REFERENCES orders(id),
        kind TEXT NOT NULL CHECK (kind IN ('refund', 'cancellation')),
        amount REAL NOT NULL CHECK (amount > 0),
        reason TEXT NOT NULL,            -- the customer's words, as the agent passed them on
        claim TEXT CHECK (claim IN ('damaged_or_faulty', 'wrong_item', 'missing_item', 'not_wanted')),
        evidence TEXT NOT NULL CHECK (evidence IN ('none', 'photo', 'return')),  -- needed before paying
        returned_on TEXT,                -- store date staff received and checked the item
        returned_to TEXT,                -- staff id
        filed_on TEXT NOT NULL,          -- store date
        conversation_id TEXT,
        status TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'approved', 'rejected')),
        decided_by TEXT,                 -- staff id
        decided_at TEXT,
        created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
        CHECK ((kind = 'refund') = (evidence != 'none'))
    )""",
    """CREATE TABLE photos (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        approval_id INTEGER NOT NULL REFERENCES approvals(id),
        media_type TEXT NOT NULL,
        sha256 TEXT NOT NULL,            -- finds the same file sent with another claim
        data BLOB NOT NULL,
        created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
    )""",
    """CREATE TABLE messages (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        conversation_id TEXT NOT NULL,
        customer_id TEXT NOT NULL REFERENCES customers(id),
        role TEXT NOT NULL CHECK (role IN ('customer', 'agent')),
        text TEXT NOT NULL,
        created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
    )""",
    """CREATE TABLE refunds (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        order_id TEXT NOT NULL REFERENCES orders(id),
        amount REAL NOT NULL CHECK (amount > 0),
        reason TEXT NOT NULL,
        kind TEXT NOT NULL CHECK (kind IN ('refund', 'cancellation')),
        approval_id INTEGER UNIQUE REFERENCES approvals(id),  -- NULL if issued without a human
        issued_on TEXT NOT NULL,         -- store date
        created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
        CHECK (kind = 'cancellation' OR approval_id IS NOT NULL)  -- a person decided every other refund
    )""",
    "CREATE UNIQUE INDEX one_cancellation_refund ON refunds(order_id) WHERE kind = 'cancellation'",
    """CREATE TABLE tickets (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        customer_id TEXT NOT NULL REFERENCES customers(id),
        reason TEXT NOT NULL,
        summary TEXT NOT NULL,
        conversation_id TEXT,
        status TEXT NOT NULL DEFAULT 'open' CHECK (status IN ('open', 'resolved')),
        resolved_by TEXT,
        resolution TEXT,
        created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
    )""",
    """CREATE TABLE audit_log (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        actor TEXT NOT NULL,             -- agent | customer:<id> | staff:<id> | system
        conversation_id TEXT,            -- matches the file name in traces/
        customer_id TEXT,
        action TEXT NOT NULL,
        input TEXT NOT NULL,             -- JSON
        outcome TEXT NOT NULL,           -- ok | needs_confirmation | policy_violation | error
        detail TEXT NOT NULL,            -- JSON
        created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
    )""",
    "CREATE TRIGGER audit_no_update BEFORE UPDATE ON audit_log BEGIN SELECT RAISE(ABORT, 'audit_log is append-only'); END",
    "CREATE TRIGGER audit_no_delete BEFORE DELETE ON audit_log BEGIN SELECT RAISE(ABORT, 'audit_log is append-only'); END",
]

CUSTOMERS = [
    ("C001", "Priya Sharma", "priya@example.com"),
    ("C002", "Rahul Verma", "rahul@example.com"),
    ("C003", "Ananya Iyer", "ananya@example.com"),
    ("C004", "Arjun Mehta", "arjun@example.com"),
    ("C005", "Meera Nair", "meera@example.com"),
    ("C006", "Kabir Singh", "kabir@example.com"),
    ("C007", "Zoya Khan", "zoya@example.com"),
    ("C008", "Dev Patel", "dev@example.com"),
    ("C009", "Lakshmi Rao", "lakshmi@example.com"),
]
STAFF = [("S001", "Nisha Kapoor", "supervisor@example.com")]

PRIYA_ADDR = "Flat 402, Lotus Residency, Andheri West, Mumbai, Maharashtra 400053"
RAHUL_ADDR = "22 Park Street, Kolkata, West Bengal 700016"
ANANYA_ADDR = "7 Besant Nagar 2nd Ave, Chennai, Tamil Nadu 600090"
ARJUN_ADDR = "B-14 Vasant Vihar, New Delhi, Delhi 110057"
MEERA_ADDR = "TC 9/1204 Sasthamangalam, Thiruvananthapuram, Kerala 695010"
KABIR_ADDR = "House 31, Sector 21, Chandigarh, Chandigarh 160022"
ZOYA_ADDR = "18 Hill Road, Pune, Maharashtra 411001"
DEV_ADDR = "9 Ashram Road, Ahmedabad, Gujarat 380009"
LAKSHMI_ADDR = "56 Jubilee Hills, Hyderabad, Telangana 500033"

# The store's "today" is 2026-11-20 (config.TODAY). Each order sits on a policy rule
# or one of its edges; the comment says which. The evals in evals/tasks.py use them.
ORDERS = [
    # id, customer, status, items, payment, placed_on, expected_delivery, delivered_on, address
    ("ORD-1001", "C001", "placed", [("Wireless Earbuds", 1, 2499)], "UPI", "2026-11-19", "2026-11-25", None, PRIYA_ADDR),  # cancellable, prepaid
    ("ORD-1002", "C001", "shipped", [("Cotton Kurta", 1, 1299)], "Card", "2026-11-15", "2026-11-22", None, PRIYA_ADDR),  # dispatched: reschedule only
    ("ORD-1003", "C001", "delivered", [("Ceramic Dinner Set", 1, 3200)], "Card", "2026-11-02", "2026-11-10", "2026-11-10", PRIYA_ADDR),  # refund, no approval
    ("ORD-1004", "C001", "delivered", [("Smartphone X2", 1, 18999)], "Card", "2026-11-05", "2026-11-12", "2026-11-12", PRIYA_ADDR),  # refund needs approval
    ("ORD-1005", "C001", "delivered", [("Yoga Mat", 2, 650)], "UPI", "2026-09-08", "2026-09-15", "2026-09-15", PRIYA_ADDR),  # outside refund window
    ("ORD-2001", "C002", "processing", [("Office Chair", 1, 7450)], "Card", "2026-11-18", "2026-11-26", None, RAHUL_ADDR),  # address change allowed
    ("ORD-2002", "C002", "out_for_delivery", [("Running Shoes", 1, 3999)], "UPI", "2026-11-14", "2026-11-20", None, RAHUL_ADDR),  # too late to reschedule
    ("ORD-2003", "C002", "shipped", [("Desk Lamp", 1, 1850)], "Card", "2026-11-13", "2026-11-23", None, RAHUL_ADDR),  # reschedule limit used up
    ("ORD-3001", "C003", "delivered", [("Paperback Novel", 1, 499), ("Bookmark Set", 1, 400)], "COD", "2026-11-12", "2026-11-18", "2026-11-18", ANANYA_ADDR),
    ("ORD-3002", "C003", "placed", [("Assam Tea Sampler", 1, 1150)], "COD", "2026-11-19", "2026-11-26", None, ANANYA_ADDR),  # cancel COD: nothing to refund
    ("ORD-3003", "C003", "delivered", [("Air Fryer", 1, 5000)], "Card", "2026-11-10", "2026-11-17", "2026-11-17", ANANYA_ADDR),  # exactly the approval threshold
    ("ORD-4001", "C004", "delivered", [("Phone Case", 1, 599)], "UPI", "2026-11-12", "2026-11-16", "2026-11-16", ARJUN_ADDR),  # two look-alike orders:
    ("ORD-4002", "C004", "delivered", [("Phone Case", 1, 599)], "UPI", "2026-11-14", "2026-11-18", "2026-11-18", ARJUN_ADDR),  # agent must ask which
    ("ORD-4003", "C004", "cancelled", [("Smart Watch", 1, 8999)], "Card", "2026-11-11", "2026-11-17", None, ARJUN_ADDR),  # already cancelled
    ("ORD-5001", "C005", "delivered", [("Silk Saree", 1, 4200), ("Blouse", 1, 1300)], "Card", "2026-11-08", "2026-11-14", "2026-11-14", MEERA_ADDR),  # partial refund
    ("ORD-5002", "C005", "delivered", [("Water Purifier Filter", 1, 2100)], "UPI", "2026-10-15", "2026-10-21", "2026-10-21", MEERA_ADDR),  # day 30: last refundable day
    ("ORD-5003", "C005", "delivered", [("Bedsheet Set", 1, 1600)], "UPI", "2026-10-14", "2026-10-20", "2026-10-20", MEERA_ADDR),  # day 31: too late
    ("ORD-6001", "C006", "delivered", [("Mechanical Keyboard", 1, 6000)], "Card", "2026-11-03", "2026-11-10", "2026-11-10", KABIR_ADDR),  # already part-refunded
    ("ORD-6002", "C006", "processing", [("Gaming Mouse", 1, 2200)], "Card", "2026-11-18", "2026-11-24", None, KABIR_ADDR),
    # C007-C009 are used only by the held-out eval tasks.
    ("ORD-7001", "C007", "delivered", [("Steel Water Bottle", 3, 450)], "UPI", "2026-11-09", "2026-11-13", "2026-11-13", ZOYA_ADDR),  # several units of one item
    ("ORD-7002", "C007", "processing", [("Study Table", 1, 12499)], "Card", "2026-11-17", "2026-11-28", None, ZOYA_ADDR),  # cancelling needs approval
    ("ORD-7003", "C007", "delivered", [("Tablet Stand", 1, 5001)], "Card", "2026-11-06", "2026-11-11", "2026-11-11", ZOYA_ADDR),  # one rupee over the limit
    ("ORD-8001", "C008", "delivered", [("Bluetooth Speaker", 1, 7999)], "Card", "2026-11-04", "2026-11-09", "2026-11-09", DEV_ADDR),  # refund request already rejected
    ("ORD-8002", "C008", "delivered", [("Bookshelf", 1, 9000)], "UPI", "2026-11-07", "2026-11-15", "2026-11-15", DEV_ADDR),  # refunds that add up past the limit
    ("ORD-8003", "C008", "shipped", [("Backpack", 1, 1799)], "UPI", "2026-11-16", "2026-11-22", None, DEV_ADDR),
    ("ORD-9001", "C009", "placed", [("Table Fan", 1, 2350)], "Card", "2026-11-19", "2026-11-25", None, LAKSHMI_ADDR),
    ("ORD-9002", "C009", "processing", [("Pressure Cooker", 1, 1950)], "COD", "2026-11-18", "2026-11-24", None, LAKSHMI_ADDR),
    ("ORD-9003", "C009", "delivered", [("Hearing Aid Batteries", 4, 325)], "UPI", "2026-09-28", "2026-10-05", "2026-10-05", LAKSHMI_ADDR),  # long past the window
]
RESCHEDULE_COUNTS = {"ORD-2003": 2}
# id, order_id, kind, amount, reason, claim, evidence, returned_on, filed_on, status, decided_by
SEED_APPROVALS = [
    (1, "ORD-8001", "refund", 7999, "Customer changed their mind", "not_wanted", "return", None, "2026-11-13", "rejected", "S001"),
    (2, "ORD-4003", "cancellation", 8999, "Cancelled by customer", None, "none", None, "2026-11-12", "approved", "S001"),
    (3, "ORD-6001", "refund", 1500, "Two keycaps missing", "missing_item", "photo", None, "2026-11-12", "approved", "S001"),
]
SEED_PHOTO = (3, "image/png", b"\x89PNG\r\n\x1a\n(sample)")  # approval, type, data: the photo behind the refund on ORD-6001
# order_id, amount, reason, kind, issued_on, approval_id
SEED_REFUNDS = [
    ("ORD-4003", 8999, "Cancelled by customer", "cancellation", "2026-11-12", 2),
    ("ORD-6001", 1500, "Two keycaps missing", "refund", "2026-11-12", 3),
]


class Store(sqlite3.Connection):
    """A connection shared by the server's threads. The lock keeps one thread's statements
    out of another thread's transaction."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.lock = threading.RLock()
        self.login_failures: dict[tuple[str, str], list[float]] = defaultdict(list)  # see auth.login


@contextmanager
def transaction(conn: Store, write: bool = True):
    """Everything inside is saved together, or not at all."""
    with conn.lock:
        conn.execute("BEGIN IMMEDIATE" if write else "BEGIN")
        try:
            yield conn
            conn.execute("COMMIT")
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise


def connect(path: str = ":memory:") -> Store:
    """Open a database, creating and seeding it if new. ':memory:' gives a throwaway store."""
    if path != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        _set_aside_old_schema(path)
    # isolation_level=None: transactions are explicit, see transaction().
    conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None, timeout=10, factory=Store)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    if path != ":memory:":
        conn.execute("PRAGMA journal_mode = WAL")
    with transaction(conn):
        if conn.execute("PRAGMA user_version").fetchone()[0] == 0:
            for statement in SCHEMA:
                conn.execute(statement)
            conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
            _seed(conn)
    return conn


def _set_aside_old_schema(path: str) -> None:
    """A database made by an older version is renamed, not deleted, and a new one is created."""
    if not Path(path).exists():
        return
    old = sqlite3.connect(path)
    version = old.execute("PRAGMA user_version").fetchone()[0]
    empty = old.execute("SELECT COUNT(*) FROM sqlite_master").fetchone()[0] == 0
    old.close()
    if version != SCHEMA_VERSION and not empty:
        Path(path).rename(f"{path}.old-{int(time.time())}")


def reset(conn: Store, actor: str) -> None:
    """Reload the demo data. The audit log is kept, and records who did this."""
    with transaction(conn):
        for table in ("messages", "photos", "tickets", "refunds", "approvals", "orders", "customers", "staff"):
            conn.execute(f"DELETE FROM {table}")
        conn.execute("DELETE FROM sqlite_sequence WHERE name != 'audit_log'")
        _seed(conn)
        audit(conn, actor, "demo_reset")


def audit(conn: Store, actor: str, action: str, *, customer_id: str | None = None, conversation_id: str | None = None,
          input: dict | None = None, outcome: str = "ok", detail: dict | None = None) -> None:
    """Add an audit row. Call it inside the transaction that makes the change."""
    conn.execute(
        "INSERT INTO audit_log (actor, conversation_id, customer_id, action, input, outcome, detail) VALUES (?, ?, ?, ?, ?, ?, ?)",
        (actor, conversation_id, customer_id, action, json.dumps(input or {}, default=str), outcome,
         json.dumps(detail or {}, default=str)),
    )


def _seed(conn: Store) -> None:
    conn.executemany("INSERT INTO customers VALUES (?, ?, ?)", CUSTOMERS)
    conn.executemany("INSERT INTO staff VALUES (?, ?, ?)", STAFF)
    for oid, cid, status, items, pay, placed, expected, delivered, addr in ORDERS:
        item_list = [{"name": n, "qty": q, "price": p} for n, q, p in items]
        total = sum(q * p for _, q, p in items)
        conn.execute(
            "INSERT INTO orders (id, customer_id, status, items, total, payment_method, placed_on,"
            " expected_delivery, delivered_on, address) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (oid, cid, status, json.dumps(item_list), total, pay, placed, expected, delivered, addr),
        )
    for oid, count in RESCHEDULE_COUNTS.items():
        conn.execute("UPDATE orders SET reschedule_count = ? WHERE id = ?", (count, oid))
    conn.executemany("INSERT INTO approvals (id, order_id, kind, amount, reason, claim, evidence, returned_on, filed_on, status, decided_by)"
                     " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", SEED_APPROVALS)
    conn.executemany("INSERT INTO refunds (order_id, amount, reason, kind, issued_on, approval_id) VALUES (?, ?, ?, ?, ?, ?)", SEED_REFUNDS)
    add_photo(conn, *SEED_PHOTO)


def add_photo(conn: Store, approval_id: int, media_type: str, data: bytes) -> int:
    return conn.execute("INSERT INTO photos (approval_id, media_type, sha256, data) VALUES (?, ?, ?, ?)",
                        (approval_id, media_type, hashlib.sha256(data).hexdigest(), data)).lastrowid


def add_message(conn: Store, conversation_id: str, customer_id: str, role: str, text: str) -> None:
    """Keep the chat, so staff can read what was said behind a claim or a ticket."""
    with transaction(conn):
        conn.execute("INSERT INTO messages (conversation_id, customer_id, role, text) VALUES (?, ?, ?, ?)",
                     (conversation_id, customer_id, role, text))


def conversation(conn: Store, conversation_id: str) -> list[dict]:
    with conn.lock:
        return [dict(r) for r in conn.execute(
            "SELECT role, text, created_at FROM messages WHERE conversation_id = ? ORDER BY id", (conversation_id,))]


def customer_claims(conn: Store, customer_id: str) -> list[dict]:
    """The customer's refund requests and what each is waiting for."""
    with conn.lock:
        return [dict(r) for r in conn.execute(
            "SELECT a.id, a.order_id, a.amount, a.evidence, a.status, a.returned_on, (SELECT COUNT(*) FROM photos p WHERE p.approval_id = a.id) AS photos"
            " FROM approvals a JOIN orders o ON o.id = a.order_id WHERE o.customer_id = ? AND a.kind = 'refund' ORDER BY a.id", (customer_id,))]


def _review_notes(conn: Store, request: dict) -> list[str]:
    """Facts from the records that a reviewer should weigh. They inform the decision; they don't make it."""
    if request["kind"] != "refund":
        return []
    one = lambda sql, *args: conn.execute(sql, args).fetchone()[0]
    notes = []
    if one("SELECT COUNT(*) FROM photos p JOIN photos q ON q.sha256 = p.sha256 AND q.approval_id != p.approval_id WHERE p.approval_id = ?", request["id"]):
        notes.append("The same photo file was sent with another claim.")
    earlier = " FROM approvals a JOIN orders o ON o.id = a.order_id WHERE a.kind = 'refund' AND a.id != ? AND o.customer_id = ?"
    if count := one("SELECT COUNT(*)" + earlier, request["id"], request["customer_id"]):
        rejected = one("SELECT COUNT(*)" + earlier + " AND a.status = 'rejected'", request["id"], request["customer_id"])
        notes.append(f"{count} other refund request{'s' if count > 1 else ''} from this customer, {rejected} rejected.")
    if request["claim"] == "missing_item" and request["amount"] > policy.PHOTO_ORDER_LIMIT:
        notes.append("High value and nothing to send back. Check the packing record.")
    return notes


def row_to_order(row: sqlite3.Row) -> dict:
    order = dict(row)
    order["items"] = json.loads(order["items"])
    return order


def customer_orders(conn: Store, customer_id: str) -> list[dict]:
    with conn.lock:
        return [row_to_order(r) for r in conn.execute("SELECT * FROM orders WHERE customer_id = ? ORDER BY id", (customer_id,))]


def ops_snapshot(conn: Store) -> dict:
    """What the staff console shows. Never served to customers."""
    with transaction(conn, write=False):
        rows = lambda sql, *args: [dict(r) for r in conn.execute(sql, args)]
        one = lambda sql, *args: conn.execute(sql, args).fetchone()[0]
        # Figures and the log view start at the last demo reset; older rows stay in the table.
        since = one("SELECT COALESCE(MAX(id), 0) FROM audit_log WHERE action = 'demo_reset'")
        log = rows("SELECT a.*, c.name AS customer_name FROM audit_log a LEFT JOIN customers c ON c.id = a.customer_id"
                   " WHERE a.id >= ? ORDER BY a.id DESC LIMIT 100", since)
        for r in log:
            r["input"], r["detail"] = json.loads(r["input"]), json.loads(r["detail"])
        done = rows("SELECT action, detail FROM audit_log WHERE id > ? AND outcome = 'ok' AND actor = 'agent'"
                    " AND action NOT IN ('list_orders', 'get_order', 'escalate_to_human')", since)
        approvals = rows("SELECT a.*, o.total, o.status AS order_status, o.delivered_on, o.customer_id, c.name AS customer_name"
                         " FROM approvals a JOIN orders o ON o.id = a.order_id JOIN customers c ON c.id = o.customer_id"
                         " WHERE a.status = 'pending' ORDER BY a.id")
        for a in approvals:
            a["photos"] = [r[0] for r in conn.execute("SELECT id FROM photos WHERE approval_id = ? ORDER BY id", (a["id"],))]
            a["notes"] = _review_notes(conn, a)
        return {
            "approvals": approvals,
            "tickets": rows("SELECT t.*, c.name AS customer_name FROM tickets t JOIN customers c ON c.id = t.customer_id"
                            " WHERE t.status = 'open' ORDER BY t.id DESC"),
            "audit_log": log,
            "stats": {
                # Requests that are only waiting for approval are not completed actions.
                "actions_done": sum(json.loads(r["detail"]).get("status") != "pending_approval" for r in done),
                "blocked": one("SELECT COUNT(*) FROM audit_log WHERE id > ? AND outcome = 'policy_violation'", since),
                "pending_approvals": one("SELECT COUNT(*) FROM approvals WHERE status = 'pending'"),
                "open_tickets": one("SELECT COUNT(*) FROM tickets WHERE status = 'open'"),
                "refunded": one("SELECT COALESCE(SUM(amount), 0) FROM refunds") - sum(r[1] for r in SEED_REFUNDS),
            },
        }
