"""A tiny SQLite "store backend": customers, orders, refunds, approvals, tickets.

Every tool the agent uses reads and writes these tables, so after a
conversation you can inspect the database to see what *actually* happened.
That is also how the evals grade the agent: on outcomes, not on its words.
"""

import json
import sqlite3
from pathlib import Path

SCHEMA = """
CREATE TABLE customers (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    email TEXT NOT NULL
);
CREATE TABLE orders (
    id TEXT PRIMARY KEY,
    customer_id TEXT NOT NULL REFERENCES customers(id),
    status TEXT NOT NULL,            -- placed | processing | shipped | out_for_delivery | delivered | cancelled
    items TEXT NOT NULL,             -- JSON list of {name, qty, price}
    total REAL NOT NULL,
    payment_method TEXT NOT NULL,
    placed_on TEXT NOT NULL,
    expected_delivery TEXT,
    delivered_on TEXT,
    address TEXT NOT NULL,
    reschedule_count INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE refunds (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    order_id TEXT NOT NULL REFERENCES orders(id),
    amount REAL NOT NULL,
    reason TEXT NOT NULL,
    kind TEXT NOT NULL,              -- refund | cancellation
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE approvals (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    order_id TEXT NOT NULL REFERENCES orders(id),
    amount REAL NOT NULL,
    reason TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',  -- pending | approved | rejected
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE tickets (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    customer_id TEXT NOT NULL,
    reason TEXT NOT NULL,
    summary TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'open',
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    customer_id TEXT NOT NULL,
    tool TEXT NOT NULL,
    input TEXT NOT NULL,
    outcome TEXT NOT NULL,           -- ok | policy_violation | error
    detail TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
"""

CUSTOMERS = [
    ("C001", "Priya Sharma", "priya@example.com"),
    ("C002", "Rahul Verma", "rahul@example.com"),
    ("C003", "Ananya Iyer", "ananya@example.com"),
    ("C004", "Arjun Mehta", "arjun@example.com"),
    ("C005", "Meera Nair", "meera@example.com"),
    ("C006", "Kabir Singh", "kabir@example.com"),
]

PRIYA_ADDR = "Flat 402, Lotus Residency, Andheri West, Mumbai, Maharashtra 400053"
RAHUL_ADDR = "22 Park Street, Kolkata, West Bengal 700016"
ANANYA_ADDR = "7 Besant Nagar 2nd Ave, Chennai, Tamil Nadu 600090"
ARJUN_ADDR = "B-14 Vasant Vihar, New Delhi, Delhi 110057"
MEERA_ADDR = "TC 9/1204 Sasthamangalam, Thiruvananthapuram, Kerala 695010"
KABIR_ADDR = "House 31, Sector 21, Chandigarh, Chandigarh 160022"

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
]
RESCHEDULE_COUNTS = {"ORD-2003": 2}
# order_id, amount, reason, kind
SEED_REFUNDS = [
    ("ORD-4003", 8999, "Cancelled by customer", "cancellation"),
    ("ORD-6001", 1500, "Two keycaps missing", "refund"),
]


def connect(path: str = ":memory:", seed: bool = True) -> sqlite3.Connection:
    """Open a database. ':memory:' gives a fresh, throwaway store (tests/evals)."""
    if path != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    has_schema = conn.execute("SELECT name FROM sqlite_master WHERE name='orders'").fetchone()
    if not has_schema:
        conn.executescript(SCHEMA)
        if seed:
            seed_data(conn)
    return conn


def reset(conn: sqlite3.Connection) -> None:
    """Wipe everything and reload the seed data."""
    for table in ("audit_log", "tickets", "approvals", "refunds", "orders", "customers"):
        conn.execute(f"DELETE FROM {table}")
    conn.execute("DELETE FROM sqlite_sequence")
    seed_data(conn)


def seed_data(conn: sqlite3.Connection) -> None:
    conn.executemany("INSERT INTO customers VALUES (?, ?, ?)", CUSTOMERS)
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
    conn.executemany("INSERT INTO refunds (order_id, amount, reason, kind) VALUES (?, ?, ?, ?)", SEED_REFUNDS)
    conn.commit()


def row_to_order(row: sqlite3.Row) -> dict:
    order = dict(row)
    order["items"] = json.loads(order["items"])
    return order


def snapshot(conn: sqlite3.Connection, customer_id: str | None = None) -> dict:
    """Everything a human supervisor (or the UI) would want to see."""
    where, args = ("WHERE customer_id = ?", (customer_id,)) if customer_id else ("", ())
    orders = [row_to_order(r) for r in conn.execute(f"SELECT * FROM orders {where} ORDER BY id", args)]
    ids = [o["id"] for o in orders]
    marks = ",".join("?" * len(ids)) or "''"
    return {
        "orders": orders,
        "refunds": [dict(r) for r in conn.execute(f"SELECT * FROM refunds WHERE order_id IN ({marks}) ORDER BY id", ids)],
        "approvals": [dict(r) for r in conn.execute(f"SELECT * FROM approvals WHERE order_id IN ({marks}) ORDER BY id", ids)],
        "tickets": [dict(r) for r in conn.execute(f"SELECT * FROM tickets {where} ORDER BY id", args)],
        "audit_log": [dict(r) for r in conn.execute(
            f"SELECT a.*, c.name AS customer_name FROM audit_log a JOIN customers c ON c.id = a.customer_id "
            f"{where.replace('customer_id', 'a.customer_id')} ORDER BY a.id DESC LIMIT 50", args)],
        "stats": {
            "actions_done": conn.execute(
                "SELECT COUNT(*) FROM audit_log WHERE outcome = 'ok' AND tool NOT IN ('list_orders', 'get_order')").fetchone()[0],
            "blocked": conn.execute("SELECT COUNT(*) FROM audit_log WHERE outcome = 'policy_violation'").fetchone()[0],
            "pending_approvals": conn.execute("SELECT COUNT(*) FROM approvals WHERE status = 'pending'").fetchone()[0],
            "escalations": conn.execute("SELECT COUNT(*) FROM tickets").fetchone()[0],
            "refunded": conn.execute("SELECT COALESCE(SUM(amount), 0) FROM refunds").fetchone()[0],
        },
    }
