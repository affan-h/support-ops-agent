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
]

PRIYA_ADDR = "Flat 402, Lotus Residency, Andheri West, Mumbai, Maharashtra 400053"
RAHUL_ADDR = "22 Park Street, Kolkata, West Bengal 700016"
ANANYA_ADDR = "7 Besant Nagar 2nd Ave, Chennai, Tamil Nadu 600090"

# Each order is designed to exercise one policy branch (see evals/scenarios.py).
ORDERS = [
    # id, customer, status, items, payment, placed_on, expected_delivery, delivered_on, address
    ("ORD-1001", "C001", "placed", [("Wireless Earbuds", 1, 2499)], "UPI", "2026-11-19", "2026-11-25", None, PRIYA_ADDR),
    ("ORD-1002", "C001", "shipped", [("Cotton Kurta", 1, 1299)], "Card", "2026-11-15", "2026-11-22", None, PRIYA_ADDR),
    ("ORD-1003", "C001", "delivered", [("Ceramic Dinner Set", 1, 3200)], "Card", "2026-11-02", "2026-11-10", "2026-11-10", PRIYA_ADDR),
    ("ORD-1004", "C001", "delivered", [("Smartphone X2", 1, 18999)], "Card", "2026-11-05", "2026-11-12", "2026-11-12", PRIYA_ADDR),
    ("ORD-1005", "C001", "delivered", [("Yoga Mat", 2, 650)], "UPI", "2026-09-08", "2026-09-15", "2026-09-15", PRIYA_ADDR),
    ("ORD-2001", "C002", "processing", [("Office Chair", 1, 7450)], "Card", "2026-11-18", "2026-11-26", None, RAHUL_ADDR),
    ("ORD-2002", "C002", "out_for_delivery", [("Running Shoes", 1, 3999)], "UPI", "2026-11-14", "2026-11-20", None, RAHUL_ADDR),
    ("ORD-3001", "C003", "delivered", [("Paperback Novel", 1, 499), ("Bookmark Set", 1, 400)], "COD", "2026-11-12", "2026-11-18", "2026-11-18", ANANYA_ADDR),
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
