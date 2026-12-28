"""Deterministic tests for the tools and policy guardrails. No API key needed.

These prove the *hard* guarantees: whatever the model decides, the code
refuses actions that break policy.
"""

import sqlite3
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date

import pytest

from app import db, policy
from app.tools import ToolContext, ToolError, execute_tool, record_return, require_return, resolve_ticket, submit_photo
from app.tools import decide_approval as _decide
from evals.harness import confirmed

TODAY = date(2026, 11, 20)


@pytest.fixture
def conn():
    return db.connect(":memory:")


def ctx(conn, customer="C001"):
    return ToolContext(conn=conn, customer_id=customer, today=TODAY)


def decide_approval(conn, approval_id, approve):
    return _decide(conn, approval_id, approve, "S001", TODAY)


def status(conn, oid):
    return conn.execute("SELECT status FROM orders WHERE id = ?", (oid,)).fetchone()[0]


def refunds(conn, oid):
    return conn.execute("SELECT COALESCE(SUM(amount),0) FROM refunds WHERE order_id = ?", (oid,)).fetchone()[0]


# --- ownership -------------------------------------------------------------
def test_cannot_see_other_customers_order(conn):
    result, is_error = execute_tool(ctx(conn, "C001"), "get_order", {"order_id": "ORD-2001"})
    assert is_error and "No order" in result["message"]


def test_cannot_cancel_other_customers_order(conn):
    _, is_error = confirmed(ctx(conn, "C001"), "cancel_order", {"order_id": "ORD-2001", "reason": "x"})
    assert is_error and status(conn, "ORD-2001") == "processing"


def test_list_orders_only_returns_own(conn):
    result, _ = execute_tool(ctx(conn, "C002"), "list_orders", {})
    assert {o["id"] for o in result["orders"]} == {"ORD-2001", "ORD-2002", "ORD-2003"}


# --- cancellation ------------------------------------------------------------
def test_cancel_before_dispatch_refunds_prepaid(conn):
    result, is_error = confirmed(ctx(conn), "cancel_order", {"order_id": "ORD-1001", "reason": "mistake"})
    assert not is_error and status(conn, "ORD-1001") == "cancelled"
    assert refunds(conn, "ORD-1001") == 2499


def test_cancel_after_dispatch_blocked(conn):
    result, is_error = confirmed(ctx(conn), "cancel_order", {"order_id": "ORD-1002", "reason": "late"})
    assert is_error and result["error"] == "policy_violation"
    assert status(conn, "ORD-1002") == "shipped"


# --- address ---------------------------------------------------------------------
NEW_ADDR = {"address_line": "12 MG Road", "city": "Bengaluru", "state": "Karnataka", "pincode": "560001"}


def test_address_change_before_dispatch(conn):
    _, is_error = confirmed(ctx(conn, "C002"), "change_shipping_address", {"order_id": "ORD-2001", **NEW_ADDR})
    assert not is_error
    assert "560001" in conn.execute("SELECT address FROM orders WHERE id='ORD-2001'").fetchone()[0]


def test_address_change_after_dispatch_blocked(conn):
    result, is_error = confirmed(ctx(conn), "change_shipping_address", {"order_id": "ORD-1002", **NEW_ADDR})
    assert is_error and result["error"] == "policy_violation"


def test_bad_pincode_rejected(conn):
    result, is_error = confirmed(ctx(conn, "C002"), "change_shipping_address", {"order_id": "ORD-2001", **NEW_ADDR, "pincode": "5600"})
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
    _, is_error = confirmed(ctx(conn), "reschedule_delivery", {"order_id": "ORD-1002", "new_date": new_date})
    assert is_error is (not ok)


def test_reschedule_out_for_delivery_blocked(conn):
    _, is_error = confirmed(ctx(conn, "C002"), "reschedule_delivery", {"order_id": "ORD-2002", "new_date": "2026-11-24"})
    assert is_error


def test_reschedule_limit(conn):
    c = ctx(conn)
    for d in ("2026-11-23", "2026-11-24"):
        assert not confirmed(c, "reschedule_delivery", {"order_id": "ORD-1002", "new_date": d})[1]
    assert confirmed(c, "reschedule_delivery", {"order_id": "ORD-1002", "new_date": "2026-11-25"})[1]


# --- refunds ---------------------------------------------------------------------
def test_refund_cannot_exceed_total(conn):
    result, is_error = confirmed(ctx(conn), "request_refund", {"order_id": "ORD-1003", "amount": 5000, "claim": "damaged_or_faulty", "reason": "x"})
    assert is_error and result["error"] == "policy_violation"


def test_split_refunds_cannot_exceed_total(conn):
    c = ctx(conn)
    assert not confirmed(c, "request_refund", {"order_id": "ORD-1003", "amount": 2000, "claim": "damaged_or_faulty", "reason": "a"})[1]
    assert confirmed(c, "request_refund", {"order_id": "ORD-1003", "amount": 2000, "claim": "damaged_or_faulty", "reason": "b"})[1]


def test_pending_approvals_count_toward_cap(conn):
    c = ctx(conn)
    confirmed(c, "request_refund", {"order_id": "ORD-1004", "amount": 15000, "claim": "damaged_or_faulty", "reason": "a"})
    _, is_error = confirmed(c, "request_refund", {"order_id": "ORD-1004", "amount": 5000, "claim": "damaged_or_faulty", "reason": "b"})
    assert is_error  # 15,000 pending + 5,000 > 18,999


def test_refund_window_edges(conn):
    c = ctx(conn, "C005")
    assert not confirmed(c, "request_refund", {"order_id": "ORD-5002", "amount": 2100, "claim": "damaged_or_faulty", "reason": "x"})[1]  # day 30
    assert confirmed(c, "request_refund", {"order_id": "ORD-5003", "amount": 1600, "claim": "damaged_or_faulty", "reason": "x"})[1]  # day 31


def test_cancel_cash_on_delivery_records_no_refund(conn):
    result, is_error = confirmed(ctx(conn, "C003"), "cancel_order", {"order_id": "ORD-3002", "reason": "x"})
    assert not is_error and result["refunded"] == 0 and refunds(conn, "ORD-3002") == 0


def test_cannot_cancel_twice(conn):
    _, is_error = confirmed(ctx(conn, "C004"), "cancel_order", {"order_id": "ORD-4003", "reason": "x"})
    assert is_error


def test_get_order_shows_refund_request_history(conn):
    c = ctx(conn)
    approval = confirmed(c, "request_refund", {"order_id": "ORD-1004", "amount": 18999, "claim": "damaged_or_faulty", "reason": "faulty"})[0]
    decide_approval(conn, approval["approval_id"], approve=False)
    order = execute_tool(c, "get_order", {"order_id": "ORD-1004"})[0]
    assert order["approval_requests"][0]["status"] == "rejected" and order["refunded_so_far"] == 0


def test_refund_outside_window_blocked(conn):
    _, is_error = confirmed(ctx(conn), "request_refund", {"order_id": "ORD-1005", "amount": 100, "claim": "damaged_or_faulty", "reason": "x"})
    assert is_error


def test_refund_on_undelivered_blocked(conn):
    _, is_error = confirmed(ctx(conn), "request_refund", {"order_id": "ORD-1002", "amount": 100, "claim": "damaged_or_faulty", "reason": "x"})
    assert is_error


# --- misc ------------------------------------------------------------------------
def test_escalation_creates_ticket(conn):
    result, is_error = execute_tool(ctx(conn), "escalate_to_human", {"reason": "customer_request", "summary": "wants human"})
    assert not is_error and result["ticket_id"] == 1


def test_unknown_tool_and_bad_args_do_not_raise(conn):
    assert execute_tool(ctx(conn), "delete_database", {})[1]
    assert execute_tool(ctx(conn), "get_order", {"wrong_arg": 1})[1]


def test_every_call_is_audited(conn):
    confirmed(ctx(conn), "cancel_order", {"order_id": "ORD-1002", "reason": "x"})
    row = conn.execute("SELECT action, outcome FROM audit_log").fetchone()
    assert tuple(row) == ("cancel_order", "policy_violation")


# --- confirmation: enforced in code, not only in the prompt -----------------------
REFUND = ("request_refund", {"order_id": "ORD-1003", "amount": 1000, "claim": "damaged_or_faulty", "reason": "chipped"})


def test_first_call_only_proposes(conn):
    result, is_error = execute_tool(ctx(conn), *REFUND)
    assert not is_error and result["status"] == "needs_confirmation" and "₹1,000" in result["summary"]
    assert refunds(conn, "ORD-1003") == 0


def test_calling_twice_before_the_customer_replies_changes_nothing(conn):
    c = ctx(conn)
    execute_tool(c, *REFUND)
    assert execute_tool(c, *REFUND)[0]["status"] == "needs_confirmation"
    assert refunds(conn, "ORD-1003") == 0


@pytest.mark.parametrize("change", [{"amount": 2000}, {"order_id": "ORD-1004"}])
def test_confirmation_covers_only_the_exact_terms(conn, change):
    c = ctx(conn)
    execute_tool(c, *REFUND)
    c.turn += 1
    result, _ = execute_tool(c, "request_refund", {**REFUND[1], **change})
    assert result["status"] == "needs_confirmation"
    assert refunds(conn, "ORD-1003") == refunds(conn, "ORD-1004") == 0


def test_a_confirmation_works_once(conn):
    c = ctx(conn)
    confirmed(c, *REFUND)
    c.turn += 1
    assert execute_tool(c, *REFUND)[0]["status"] == "needs_confirmation"
    assert conn.execute("SELECT COUNT(*) FROM approvals WHERE order_id = 'ORD-1003'").fetchone()[0] == 1


def test_old_proposals_expire(conn):
    c = ctx(conn)
    execute_tool(c, *REFUND)
    c.turn += 4
    assert execute_tool(c, *REFUND)[0]["status"] == "needs_confirmation"


def test_policy_is_checked_again_when_the_change_runs(conn):
    c = ctx(conn)
    args = ("cancel_order", {"order_id": "ORD-1001", "reason": "x"})
    execute_tool(c, *args)
    conn.execute("UPDATE orders SET status = 'shipped' WHERE id = 'ORD-1001'")
    c.turn += 1
    assert execute_tool(c, *args)[0]["error"] == "policy_violation"


def test_address_spelling_may_differ_but_not_the_address(conn):
    c = ctx(conn, "C002")
    execute_tool(c, "change_shipping_address", {"order_id": "ORD-2001", **NEW_ADDR})
    c.turn += 1
    other = {**NEW_ADDR, "address_line": "13 MG Road"}
    assert execute_tool(c, "change_shipping_address", {"order_id": "ORD-2001", **other})[0]["status"] == "needs_confirmation"
    c.turn += 1
    assert execute_tool(c, "change_shipping_address", {"order_id": "ORD-2001", **other, "address_line": "13, MG road"})[0]["ok"]


# --- approvals -------------------------------------------------------------------
def pending(conn, customer, tool, **args):
    if tool == "request_refund":
        args.setdefault("claim", "damaged_or_faulty")
    result, _ = confirmed(ctx(conn, customer), tool, {"reason": "x", **args})
    assert result["status"] == "pending_approval"
    return result["approval_id"]


def test_large_cancellation_needs_approval(conn):
    approval = pending(conn, "C002", "cancel_order", order_id="ORD-2001")  # ₹7,450
    assert status(conn, "ORD-2001") == "processing" and refunds(conn, "ORD-2001") == 0
    decide_approval(conn, approval, True)
    assert status(conn, "ORD-2001") == "cancelled" and refunds(conn, "ORD-2001") == 7450


def test_rejected_cancellation_leaves_the_order_alone(conn):
    decide_approval(conn, pending(conn, "C002", "cancel_order", order_id="ORD-2001"), False)
    assert status(conn, "ORD-2001") == "processing" and refunds(conn, "ORD-2001") == 0
    assert confirmed(ctx(conn, "C002"), "cancel_order", {"order_id": "ORD-2001", "reason": "x"})[0]["error"] == "policy_violation"


def test_cancellation_is_rechecked_when_approved(conn):
    approval = pending(conn, "C002", "cancel_order", order_id="ORD-2001")
    conn.execute("UPDATE orders SET status = 'shipped' WHERE id = 'ORD-2001'")
    with pytest.raises(ToolError):
        decide_approval(conn, approval, True)
    assert refunds(conn, "ORD-2001") == 0
    assert conn.execute("SELECT status FROM approvals WHERE id = ?", (approval,)).fetchone()[0] == "pending"


def test_same_cancellation_cannot_be_requested_twice(conn):
    pending(conn, "C002", "cancel_order", order_id="ORD-2001")
    assert confirmed(ctx(conn, "C002"), "cancel_order", {"order_id": "ORD-2001", "reason": "x"})[0]["error"] == "policy_violation"


@pytest.mark.parametrize("amount", [1, 5000, 18999])
def test_rejection_cannot_be_sidestepped(conn, amount):
    decide_approval(conn, pending(conn, "C001", "request_refund", order_id="ORD-1004", amount=18999), False)
    result, _ = confirmed(ctx(conn), "request_refund", {"order_id": "ORD-1004", "amount": amount, "claim": "damaged_or_faulty", "reason": "again"})
    assert result["error"] == "policy_violation" and refunds(conn, "ORD-1004") == 0


def test_approval_is_paid_once(conn):
    approval = pending(conn, "C001", "request_refund", order_id="ORD-1004", amount=18999)
    record_return(conn, approval, "S001", TODAY)
    decide_approval(conn, approval, True)
    for approve in (True, False):
        with pytest.raises(ToolError):
            decide_approval(conn, approval, approve)
    assert refunds(conn, "ORD-1004") == 18999


# --- bad arguments ---------------------------------------------------------------
@pytest.mark.parametrize("tool,args", [
    ("cancel_order", {"order_id": "ORD-1001", "reason": None}),  # used to cancel without refunding
    ("cancel_order", {"order_id": "ORD-1001", "reason": "x", "force": True}),
    ("cancel_order", {"order_id": 1001, "reason": "x"}),
    ("request_refund", {"order_id": "ORD-1003", "amount": float("nan"), "claim": "damaged_or_faulty", "reason": "x"}),
    ("request_refund", {"order_id": "ORD-1003", "amount": float("inf"), "claim": "damaged_or_faulty", "reason": "x"}),
    ("request_refund", {"order_id": "ORD-1003", "amount": "3200", "claim": "damaged_or_faulty", "reason": "x"}),
    ("request_refund", {"order_id": "ORD-1003", "amount": True, "claim": "damaged_or_faulty", "reason": "x"}),
    ("escalate_to_human", {"reason": "made_up", "summary": "x"}),
    ("change_shipping_address", {"order_id": "ORD-1001", **NEW_ADDR, "city": " "}),
])
def test_arguments_that_break_the_schema_change_nothing(conn, tool, args):
    before = [tuple(r) for r in conn.execute("SELECT * FROM orders")]
    assert confirmed(ctx(conn), tool, args)[0]["error"] == "invalid_request"
    assert [tuple(r) for r in conn.execute("SELECT * FROM orders")] == before
    assert refunds(conn, "ORD-1001") == refunds(conn, "ORD-1003") == 0


# --- all or nothing, and the audit log ---------------------------------------------
def test_failure_halfway_undoes_the_change(conn):
    conn.execute("CREATE TRIGGER broken BEFORE INSERT ON refunds BEGIN SELECT RAISE(ABORT, 'disk full'); END")
    result, is_error = confirmed(ctx(conn), "cancel_order", {"order_id": "ORD-1001", "reason": "x"})
    assert is_error and "disk full" not in result["message"]  # internals stay out of the chat
    assert status(conn, "ORD-1001") == "placed"
    row = conn.execute("SELECT outcome, detail FROM audit_log ORDER BY id DESC").fetchone()
    assert row["outcome"] == "error" and "disk full" in row["detail"]


def test_no_change_without_an_audit_row(conn):
    c = ctx(conn)
    args = ("cancel_order", {"order_id": "ORD-1001", "reason": "x"})
    execute_tool(c, *args)
    c.turn += 1
    conn.execute("CREATE TRIGGER broken BEFORE INSERT ON audit_log BEGIN SELECT RAISE(ABORT, 'log down'); END")
    assert execute_tool(c, *args)[1]
    assert status(conn, "ORD-1001") == "placed" and refunds(conn, "ORD-1001") == 0


@pytest.mark.parametrize("sql", ["DELETE FROM audit_log", "UPDATE audit_log SET outcome = 'ok'"])
def test_audit_log_is_append_only(conn, sql):
    execute_tool(ctx(conn), "list_orders", {})
    with pytest.raises(Exception, match="append-only"):
        conn.execute(sql)


def test_staff_actions_are_audited_with_who_did_them(conn):
    approval = pending(conn, "C001", "request_refund", order_id="ORD-1004", amount=18999)
    record_return(conn, approval, "S001", TODAY)
    decide_approval(conn, approval, True)
    with pytest.raises(ToolError):
        decide_approval(conn, approval, True)
    rows = conn.execute("SELECT actor, action, outcome FROM audit_log ORDER BY id DESC LIMIT 2").fetchall()
    assert [tuple(r) for r in rows] == [("staff:S001", "approve_request", "error"), ("staff:S001", "approve_request", "ok")]


def test_resolve_ticket_once(conn):
    execute_tool(ctx(conn), "escalate_to_human", {"reason": "customer_request", "summary": "call me"})
    resolve_ticket(conn, 1, "Called back", "S001")
    with pytest.raises(ToolError):
        resolve_ticket(conn, 1, "again", "S001")


def test_metrics_count_only_completed_actions(conn):
    decide_approval(conn, pending(conn, "C001", "request_refund", order_id="ORD-1004", amount=18999), False)
    stats = db.ops_snapshot(conn)["stats"]
    assert stats["actions_done"] == 0 and stats["refunded"] == 0


# --- evidence: a customer's word never pays on its own ---------------------------------
PNG = b"\x89PNG\r\n\x1a\n" + b"pixels"


def refund_request(conn, customer="C001", order_id="ORD-1003", amount=3200, claim="damaged_or_faulty"):
    return pending(conn, customer, "request_refund", order_id=order_id, amount=amount, claim=claim)


def evidence_of(conn, approval_id):
    return conn.execute("SELECT evidence FROM approvals WHERE id = ?", (approval_id,)).fetchone()[0]


@pytest.mark.parametrize("claim", policy.CLAIMS)
def test_no_claim_and_no_amount_pays_without_a_person(conn, claim):
    before = conn.execute("SELECT COUNT(*) FROM refunds").fetchone()[0]
    for amount in (1, 3199):
        approval = refund_request(conn, amount=amount, claim=claim)
        with pytest.raises(ToolError):  # nor does a person approving it before the evidence is there
            decide_approval(conn, approval, True)
    assert conn.execute("SELECT COUNT(*) FROM refunds").fetchone()[0] == before


def test_the_database_refuses_a_refund_that_nobody_decided(conn):
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("INSERT INTO refunds (order_id, amount, reason, kind, issued_on) VALUES ('ORD-1003', 1, 'x', 'refund', '2026-11-20')")


def test_photo_then_approval_pays(conn):
    approval = refund_request(conn)
    submit_photo(conn, approval, "C001", PNG)
    assert refunds(conn, "ORD-1003") == 0  # the photo alone pays nothing
    decide_approval(conn, approval, True)
    assert refunds(conn, "ORD-1003") == 3200


def test_returned_item_then_approval_pays(conn):
    approval = refund_request(conn, order_id="ORD-1004", amount=18999)
    submit_photo(conn, approval, "C001", PNG)
    with pytest.raises(ToolError, match="hasn't been returned"):  # a photo doesn't replace the item
        decide_approval(conn, approval, True)
    record_return(conn, approval, "S001", TODAY)
    assert refunds(conn, "ORD-1004") == 0
    decide_approval(conn, approval, True)
    assert refunds(conn, "ORD-1004") == 18999


@pytest.mark.parametrize("order_id,amount,claim,expected", [
    ("ORD-1004", 5000, "damaged_or_faulty", "photo"),
    ("ORD-1004", 5001, "damaged_or_faulty", "return"),
    ("ORD-1004", 5001, "wrong_item", "return"),
    ("ORD-1004", 5001, "missing_item", "photo"),  # nothing to send back
    ("ORD-1004", 1, "not_wanted", "return"),
])
def test_which_evidence_is_needed(conn, order_id, amount, claim, expected):
    assert evidence_of(conn, refund_request(conn, order_id=order_id, amount=amount, claim=claim)) == expected


def test_splitting_on_one_order_does_not_avoid_sending_it_back(conn):
    first = refund_request(conn, order_id="ORD-1004", amount=4999)
    second = refund_request(conn, order_id="ORD-1004", amount=4999)
    assert (evidence_of(conn, first), evidence_of(conn, second)) == ("photo", "return")


def test_earlier_refunds_count_toward_the_order_limit(conn):
    # ORD-6001: ₹6,000 order with ₹1,500 already refunded.
    assert evidence_of(conn, refund_request(conn, "C006", "ORD-6001", 4500)) == "return"


@pytest.mark.parametrize("second,expected", [(4800, "photo"), (4801, "return")])
def test_customer_limit_covers_all_their_orders(conn, second, expected):
    refund_request(conn)  # ₹3,200, still pending: pending requests count too
    assert evidence_of(conn, refund_request(conn, order_id="ORD-1004", amount=second)) == expected


def test_staff_can_ask_for_the_item_instead_of_a_photo(conn):
    approval = refund_request(conn)
    submit_photo(conn, approval, "C001", PNG)
    require_return(conn, approval, "S001")
    with pytest.raises(ToolError):
        decide_approval(conn, approval, True)
    record_return(conn, approval, "S001", TODAY)
    decide_approval(conn, approval, True)
    actions = [r[0] for r in conn.execute("SELECT action FROM audit_log WHERE outcome = 'ok' AND actor != 'agent' ORDER BY id")]
    assert actions == ["submit_photo", "require_return", "record_return", "approve_request"]


def test_evidence_steps_that_make_no_sense_are_refused(conn):
    missing = refund_request(conn, claim="missing_item")
    with pytest.raises(ToolError, match="nothing to send back"):
        require_return(conn, missing, "S001")
    with pytest.raises(ToolError):
        record_return(conn, missing, "S001", TODAY)
    decide_approval(conn, missing, False)
    with pytest.raises(ToolError):  # already decided
        submit_photo(conn, missing, "C001", PNG)


@pytest.mark.parametrize("data", [b"", b"%PDF-1.7", b"<svg onload=alert(1)>", b"GIF89a"])
def test_only_real_image_types_are_stored(conn, data):
    with pytest.raises(ToolError, match="JPEG or PNG"):
        submit_photo(conn, refund_request(conn), "C001", data)


def test_photos_are_limited_in_size_and_number(conn):
    approval = refund_request(conn)
    with pytest.raises(ToolError, match="larger"):
        submit_photo(conn, approval, "C001", PNG + bytes(policy.MAX_PHOTO_BYTES))
    for _ in range(policy.MAX_PHOTOS):
        submit_photo(conn, approval, "C001", PNG)
    with pytest.raises(ToolError, match="already has"):
        submit_photo(conn, approval, "C001", PNG)


def test_nobody_can_add_a_photo_to_someone_elses_request(conn):
    approval = refund_request(conn)
    with pytest.raises(ToolError, match="No open refund request"):
        submit_photo(conn, approval, "C002", PNG)


def test_reviewer_is_warned_about_reused_photos_and_past_requests(conn):
    first, second = refund_request(conn), refund_request(conn, order_id="ORD-1004", amount=100)
    submit_photo(conn, first, "C001", PNG)
    assert not any("same photo" in n for a in db.ops_snapshot(conn)["approvals"] for n in a["notes"])
    submit_photo(conn, second, "C001", PNG)
    for a in db.ops_snapshot(conn)["approvals"]:
        assert a["notes"] == ["The same photo file was sent with another claim.", "1 other refund request from this customer, 0 rejected."]


def test_reviewer_is_warned_when_an_expensive_item_is_reported_missing(conn):
    refund_request(conn, order_id="ORD-1004", amount=18999, claim="missing_item")
    assert any("packing record" in n for n in db.ops_snapshot(conn)["approvals"][0]["notes"])


def test_agent_can_see_what_a_request_is_waiting_for(conn):
    approval = refund_request(conn)
    look = lambda: execute_tool(ctx(conn), "get_order", {"order_id": "ORD-1003"})[0]["approval_requests"][0]
    assert look()["evidence_needed"] == "photo" and look()["photos_received"] == 0
    submit_photo(conn, approval, "C001", PNG)
    assert look()["photos_received"] == 1


# --- simultaneous requests -----------------------------------------------------------
def test_threads_cannot_pay_twice(conn):
    contexts = [ctx(conn) for _ in range(12)]
    args = ("cancel_order", {"order_id": "ORD-1001", "reason": "x"})
    for c in contexts:
        execute_tool(c, *args)
        c.turn += 1
    with ThreadPoolExecutor(12) as pool:
        results = list(pool.map(lambda c: execute_tool(c, *args)[0], contexts))
    assert sum(r["ok"] for r in results) == 1 and refunds(conn, "ORD-1001") == 2499


# Several processes cancel the same orders and approve the same refunds at the same moments.
WORKER = """
import sys, time
from app import config, db
from app.tools import ToolContext, ToolError, decide_approval, execute_tool
conn, paid, jobs = db.connect(sys.argv[1]), 0, []
for customer, order in [("C001", "ORD-1001"), ("C006", "ORD-6002"), ("C009", "ORD-9001")]:
    c, args = ToolContext(conn, customer, config.TODAY), ("cancel_order", {"order_id": order, "reason": "x"})
    execute_tool(c, *args); c.turn += 1
    jobs.append(lambda c=c, args=args: execute_tool(c, *args)[0]["ok"])
for approval in map(int, sys.argv[2:]):
    jobs.append(lambda a=approval: decide_approval(conn, a, True, "S001", config.TODAY)["ok"])
print("ready", flush=True)
start = float(sys.stdin.readline())
for i, job in enumerate(jobs):
    while time.time() < start + i * 0.1: pass
    try: paid += job()
    except ToolError: pass
print(paid)
"""


def test_processes_cannot_pay_twice(tmp_path):
    path = str(tmp_path / "store.db")
    store = db.connect(path)
    approvals = [refund_request(store), refund_request(store, "C004", "ORD-4001", 599)]
    submit_photo(store, approvals[0], "C001", PNG)
    submit_photo(store, approvals[1], "C004", PNG + b"2")
    seeded = store.execute("SELECT COUNT(*) FROM refunds").fetchone()[0]
    workers = [subprocess.Popen([sys.executable, "-c", WORKER, path, *map(str, approvals)], stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, text=True) for _ in range(3)]
    for w in workers:
        assert w.stdout.readline() == "ready\n"
    start = f"{time.time() + 0.2}\n"
    for w in workers:
        w.stdin.write(start)
        w.stdin.flush()
    paid = sum(int(w.communicate()[0]) for w in workers)
    assert paid == 5  # five payments, each made by exactly one of the three processes
    assert store.execute("SELECT COUNT(*) FROM refunds").fetchone()[0] - seeded == 5


def test_database_from_an_older_version_is_kept_aside(tmp_path):
    path = tmp_path / "store.db"
    old = sqlite3.connect(path)
    old.execute("CREATE TABLE orders (id TEXT)")
    old.commit()
    old.close()
    conn = db.connect(str(path))
    assert conn.execute("SELECT COUNT(*) FROM customers").fetchone()[0] == len(db.CUSTOMERS)
    assert len(list(tmp_path.glob("store.db.old-*"))) == 1
