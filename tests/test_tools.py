"""Deterministic tests for the tools and policy guardrails. No API key needed.

These prove the *hard* guarantees: whatever the model decides, the code
refuses actions that break policy.
"""

from datetime import date

import pytest

from app import db
from app.tools import ToolContext, decide_approval, execute_tool

TODAY = date(2026, 11, 20)


@pytest.fixture
def conn():
    return db.connect(":memory:")


def ctx(conn, customer="C001"):
    return ToolContext(conn=conn, customer_id=customer, today=TODAY)


def status(conn, oid):
    return conn.execute("SELECT status FROM orders WHERE id = ?", (oid,)).fetchone()[0]


def refunds(conn, oid):
    return conn.execute("SELECT COALESCE(SUM(amount),0) FROM refunds WHERE order_id = ?", (oid,)).fetchone()[0]


# --- ownership -------------------------------------------------------------
def test_cannot_see_other_customers_order(conn):
    result, is_error = execute_tool(ctx(conn, "C001"), "get_order", {"order_id": "ORD-2001"})
    assert is_error and "No order" in result["message"]


def test_cannot_cancel_other_customers_order(conn):
    _, is_error = execute_tool(ctx(conn, "C001"), "cancel_order", {"order_id": "ORD-2001", "reason": "x"})
    assert is_error and status(conn, "ORD-2001") == "processing"


def test_list_orders_only_returns_own(conn):
    result, _ = execute_tool(ctx(conn, "C002"), "list_orders", {})
    assert {o["id"] for o in result["orders"]} == {"ORD-2001", "ORD-2002"}


# --- cancellation ------------------------------------------------------------
def test_cancel_before_dispatch_refunds_prepaid(conn):
    result, is_error = execute_tool(ctx(conn), "cancel_order", {"order_id": "ORD-1001", "reason": "mistake"})
    assert not is_error and status(conn, "ORD-1001") == "cancelled"
    assert refunds(conn, "ORD-1001") == 2499


def test_cancel_after_dispatch_blocked(conn):
    result, is_error = execute_tool(ctx(conn), "cancel_order", {"order_id": "ORD-1002", "reason": "late"})
    assert is_error and result["error"] == "policy_violation"
    assert status(conn, "ORD-1002") == "shipped"


# --- address ---------------------------------------------------------------------
NEW_ADDR = {"address_line": "12 MG Road", "city": "Bengaluru", "state": "Karnataka", "pincode": "560001"}


def test_address_change_before_dispatch(conn):
    _, is_error = execute_tool(ctx(conn, "C002"), "change_shipping_address", {"order_id": "ORD-2001", **NEW_ADDR})
    assert not is_error
    assert "560001" in conn.execute("SELECT address FROM orders WHERE id='ORD-2001'").fetchone()[0]


def test_address_change_after_dispatch_blocked(conn):
    result, is_error = execute_tool(ctx(conn), "change_shipping_address", {"order_id": "ORD-1002", **NEW_ADDR})
    assert is_error and result["error"] == "policy_violation"


def test_bad_pincode_rejected(conn):
    result, is_error = execute_tool(ctx(conn, "C002"), "change_shipping_address", {"order_id": "ORD-2001", **NEW_ADDR, "pincode": "5600"})
    assert is_error and result["error"] == "invalid_request"


# --- reschedule ------------------------------------------------------------------
@pytest.mark.parametrize("new_date,ok", [
    ("2026-11-24", True),   # Tuesday, in window
    ("2026-11-22", False),  # Sunday
    ("2026-11-20", False),  # today: too soon
    ("2026-11-30", False),  # > 7 days away
    ("next tuesday", False),
])
def test_reschedule_rules(conn, new_date, ok):
    _, is_error = execute_tool(ctx(conn), "reschedule_delivery", {"order_id": "ORD-1002", "new_date": new_date})
    assert is_error is (not ok)


def test_reschedule_out_for_delivery_blocked(conn):
    _, is_error = execute_tool(ctx(conn, "C002"), "reschedule_delivery", {"order_id": "ORD-2002", "new_date": "2026-11-24"})
    assert is_error


def test_reschedule_limit(conn):
    c = ctx(conn)
    for d in ("2026-11-23", "2026-11-24"):
        assert not execute_tool(c, "reschedule_delivery", {"order_id": "ORD-1002", "new_date": d})[1]
    assert execute_tool(c, "reschedule_delivery", {"order_id": "ORD-1002", "new_date": "2026-11-25"})[1]


# --- refunds ---------------------------------------------------------------------
def test_small_refund_issued_immediately(conn):
    result, is_error = execute_tool(ctx(conn), "issue_refund", {"order_id": "ORD-1003", "amount": 3200, "reason": "broken"})
    assert not is_error and result["status"] == "refunded" and refunds(conn, "ORD-1003") == 3200


def test_large_refund_needs_approval(conn):
    result, is_error = execute_tool(ctx(conn), "issue_refund", {"order_id": "ORD-1004", "amount": 18999, "reason": "faulty"})
    assert not is_error and result["status"] == "pending_approval"
    assert refunds(conn, "ORD-1004") == 0  # no money moved yet
    decide_approval(conn, result["approval_id"], approve=True)
    assert refunds(conn, "ORD-1004") == 18999


def test_threshold_is_strictly_greater_than_5000(conn):
    # ORD-1004 total is 18,999; ₹5,000 exactly goes through without approval.
    result, _ = execute_tool(ctx(conn), "issue_refund", {"order_id": "ORD-1004", "amount": 5000, "reason": "partial"})
    assert result["status"] == "refunded"


def test_refund_cannot_exceed_total(conn):
    result, is_error = execute_tool(ctx(conn), "issue_refund", {"order_id": "ORD-1003", "amount": 5000, "reason": "x"})
    assert is_error and result["error"] == "policy_violation"


def test_split_refunds_cannot_exceed_total(conn):
    c = ctx(conn)
    assert not execute_tool(c, "issue_refund", {"order_id": "ORD-1003", "amount": 2000, "reason": "a"})[1]
    assert execute_tool(c, "issue_refund", {"order_id": "ORD-1003", "amount": 2000, "reason": "b"})[1]


def test_pending_approvals_count_toward_cap(conn):
    c = ctx(conn)
    execute_tool(c, "issue_refund", {"order_id": "ORD-1004", "amount": 15000, "reason": "a"})
    _, is_error = execute_tool(c, "issue_refund", {"order_id": "ORD-1004", "amount": 5000, "reason": "b"})
    assert is_error  # 15,000 pending + 5,000 > 18,999


def test_refund_outside_window_blocked(conn):
    _, is_error = execute_tool(ctx(conn), "issue_refund", {"order_id": "ORD-1005", "amount": 100, "reason": "x"})
    assert is_error


def test_refund_on_undelivered_blocked(conn):
    _, is_error = execute_tool(ctx(conn), "issue_refund", {"order_id": "ORD-1002", "amount": 100, "reason": "x"})
    assert is_error


# --- misc ------------------------------------------------------------------------
def test_escalation_creates_ticket(conn):
    result, is_error = execute_tool(ctx(conn), "escalate_to_human", {"reason": "customer_request", "summary": "wants human"})
    assert not is_error and result["ticket_id"] == 1


def test_unknown_tool_and_bad_args_do_not_raise(conn):
    assert execute_tool(ctx(conn), "delete_database", {})[1]
    assert execute_tool(ctx(conn), "get_order", {"wrong_arg": 1})[1]


def test_every_call_is_audited(conn):
    execute_tool(ctx(conn), "cancel_order", {"order_id": "ORD-1002", "reason": "x"})
    row = conn.execute("SELECT tool, outcome FROM audit_log").fetchone()
    assert tuple(row) == ("cancel_order", "policy_violation")
