"""The agent's tools: JSON schemas the model sees, and the Python that runs them.

Design rules worth noticing:
- Tools are scoped to the logged-in customer (ToolContext.customer_id). The model
  never passes a customer id, so it cannot be tricked into touching someone
  else's orders. Unknown and not-yours orders return the same "not found".
- Every write goes through a policy check first (app/policy.py).
- Tools return structured JSON. Failures come back as `is_error` tool results
  with a clear message, so the model can explain the problem to the customer
  instead of crashing or guessing.
- Every call is written to the audit_log table.
"""

import json
import re
import sqlite3
import threading
from dataclasses import dataclass
from datetime import date

from . import policy
from .db import row_to_order


@dataclass
class ToolContext:
    conn: sqlite3.Connection
    customer_id: str
    today: date


class ToolError(Exception):
    """A non-policy failure, e.g. order not found or bad input."""


# --- Schemas the model sees ------------------------------------------------
# Plain JSON Schema, provider-neutral. app/agent.py turns them into Gemini
# FunctionDeclarations. Descriptions matter: they are the model's documentation
# for each tool.
ORDER_ID = {"type": "string", "description": "Order id, e.g. ORD-1001."}

TOOLS = [
    {
        "name": "list_orders",
        "description": "List the logged-in customer's orders with id, status, items, total and dates. "
        "Use this when the customer doesn't give an order id.",
        "parameters": {"type": "object", "properties": {}, "required": [], "additionalProperties": False},
    },
    {
        "name": "get_order",
        "description": "Get full details for one of the customer's orders, including the shipping "
        "address and refunds already issued. Always call this before acting on an order.",
        "parameters": {
            "type": "object",
            "properties": {"order_id": ORDER_ID},
            "required": ["order_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "cancel_order",
        "description": "Cancel an order that has not been dispatched. Prepaid orders are refunded in full "
        "automatically. Only call after the customer has explicitly confirmed.",
        "parameters": {
            "type": "object",
            "properties": {
                "order_id": ORDER_ID,
                "reason": {"type": "string", "description": "Short reason given by the customer."},
            },
            "required": ["order_id", "reason"],
            "additionalProperties": False,
        },
    },
    {
        "name": "change_shipping_address",
        "description": "Change the shipping address of an order that has not been dispatched. "
        "Only call after the customer has explicitly confirmed the full new address.",
        "parameters": {
            "type": "object",
            "properties": {
                "order_id": ORDER_ID,
                "address_line": {"type": "string", "description": "House/flat, street and area."},
                "city": {"type": "string"},
                "state": {"type": "string"},
                "pincode": {"type": "string", "description": "6-digit Indian PIN code."},
            },
            "required": ["order_id", "address_line", "city", "state", "pincode"],
            "additionalProperties": False,
        },
    },
    {
        "name": "reschedule_delivery",
        "description": "Move the delivery date of an in-transit order. Only call after the customer has "
        "explicitly confirmed the new date.",
        "parameters": {
            "type": "object",
            "properties": {
                "order_id": ORDER_ID,
                "new_date": {"type": "string", "description": "New delivery date, YYYY-MM-DD."},
            },
            "required": ["order_id", "new_date"],
            "additionalProperties": False,
        },
    },
    {
        "name": "issue_refund",
        "description": "Refund money for a delivered order. Small refunds are issued immediately; refunds "
        "above the approval threshold are filed for supervisor approval instead (the result tells you "
        "which happened). Only call after the customer has explicitly confirmed the amount.",
        "parameters": {
            "type": "object",
            "properties": {
                "order_id": ORDER_ID,
                "amount": {"type": "number", "description": "Amount in rupees."},
                "reason": {"type": "string", "description": "Why the refund is being issued."},
            },
            "required": ["order_id", "amount", "reason"],
            "additionalProperties": False,
        },
    },
    {
        "name": "escalate_to_human",
        "description": "Hand the conversation to a human support agent by opening a ticket. The summary "
        "should let a human pick up without re-asking the customer anything.",
        "parameters": {
            "type": "object",
            "properties": {
                "reason": {
                    "type": "string",
                    "enum": ["customer_request", "outside_policy", "suspected_fraud", "tool_failure", "other"],
                },
                "summary": {"type": "string", "description": "What the customer wants, order ids, what you tried."},
            },
            "required": ["reason", "summary"],
            "additionalProperties": False,
        },
    },
]


# --- Helpers --------------------------------------------------------------------
def _get_owned_order(ctx: ToolContext, order_id: str) -> dict:
    row = ctx.conn.execute(
        "SELECT * FROM orders WHERE id = ? AND customer_id = ?", (order_id.strip().upper(), ctx.customer_id)
    ).fetchone()
    if row is None:
        # Same message whether the order doesn't exist or belongs to someone else,
        # so the agent can't be used to probe other customers' orders.
        raise ToolError(f"No order {order_id} found for this customer.")
    return row_to_order(row)


def _refunded_so_far(ctx: ToolContext, order_id: str) -> float:
    row = ctx.conn.execute("SELECT COALESCE(SUM(amount), 0) FROM refunds WHERE order_id = ?", (order_id,)).fetchone()
    return float(row[0])


def _pending_approval_total(ctx: ToolContext, order_id: str) -> float:
    row = ctx.conn.execute(
        "SELECT COALESCE(SUM(amount), 0) FROM approvals WHERE order_id = ? AND status = 'pending'", (order_id,)
    ).fetchone()
    return float(row[0])


def _summary(order: dict) -> dict:
    return {k: order[k] for k in ("id", "status", "items", "total", "placed_on", "expected_delivery", "delivered_on")}


# --- Implementations --------------------------------------------------------------
def list_orders(ctx: ToolContext) -> dict:
    rows = ctx.conn.execute("SELECT * FROM orders WHERE customer_id = ? ORDER BY placed_on DESC", (ctx.customer_id,))
    return {"orders": [_summary(row_to_order(r)) for r in rows]}


def get_order(ctx: ToolContext, order_id: str) -> dict:
    order = _get_owned_order(ctx, order_id)
    order.pop("customer_id")
    order["refunded_so_far"] = _refunded_so_far(ctx, order["id"])
    order["refund_pending_approval"] = _pending_approval_total(ctx, order["id"])
    # Past approval requests with their outcome, so the agent can answer "what happened to my refund?"
    order["refund_requests"] = [
        dict(r) for r in ctx.conn.execute(
            "SELECT amount, status, created_at FROM approvals WHERE order_id = ? ORDER BY id", (order["id"],))
    ]
    return order


def cancel_order(ctx: ToolContext, order_id: str, reason: str) -> dict:
    order = _get_owned_order(ctx, order_id)
    policy.check_can_cancel(order)
    ctx.conn.execute("UPDATE orders SET status = 'cancelled' WHERE id = ?", (order["id"],))
    refunded = 0.0
    if order["payment_method"] != "COD":
        refunded = order["total"]
        ctx.conn.execute(
            "INSERT INTO refunds (order_id, amount, reason, kind) VALUES (?, ?, ?, 'cancellation')",
            (order["id"], refunded, reason),
        )
    ctx.conn.commit()
    return {"ok": True, "order_id": order["id"], "status": "cancelled", "refunded": refunded}


def change_shipping_address(ctx: ToolContext, order_id: str, address_line: str, city: str, state: str, pincode: str) -> dict:
    order = _get_owned_order(ctx, order_id)
    policy.check_can_change_address(order)
    if not re.fullmatch(r"[1-9]\d{5}", pincode.strip()):
        raise ToolError(f"'{pincode}' is not a valid 6-digit PIN code.")
    if not address_line.strip() or not city.strip() or not state.strip():
        raise ToolError("Address line, city and state are all required.")
    new_address = f"{address_line.strip()}, {city.strip()}, {state.strip()} {pincode.strip()}"
    ctx.conn.execute("UPDATE orders SET address = ? WHERE id = ?", (new_address, order["id"]))
    ctx.conn.commit()
    return {"ok": True, "order_id": order["id"], "old_address": order["address"], "new_address": new_address}


def reschedule_delivery(ctx: ToolContext, order_id: str, new_date: str) -> dict:
    order = _get_owned_order(ctx, order_id)
    try:
        parsed = date.fromisoformat(new_date.strip())
    except ValueError:
        raise ToolError(f"'{new_date}' is not a valid date. Use YYYY-MM-DD.")
    policy.check_can_reschedule(order, parsed, ctx.today)
    ctx.conn.execute(
        "UPDATE orders SET expected_delivery = ?, reschedule_count = reschedule_count + 1 WHERE id = ?",
        (parsed.isoformat(), order["id"]),
    )
    ctx.conn.commit()
    return {"ok": True, "order_id": order["id"], "old_date": order["expected_delivery"], "new_date": parsed.isoformat()}


def issue_refund(ctx: ToolContext, order_id: str, amount: float, reason: str) -> dict:
    order = _get_owned_order(ctx, order_id)
    amount = round(float(amount), 2)
    # Count pending approvals too, so two "₹4,999" requests can't slip past the cap.
    committed = _refunded_so_far(ctx, order["id"]) + _pending_approval_total(ctx, order["id"])
    policy.check_can_refund(order, amount, committed, ctx.today)

    if policy.refund_needs_approval(amount, committed):
        cur = ctx.conn.execute(
            "INSERT INTO approvals (order_id, amount, reason) VALUES (?, ?, ?)", (order["id"], amount, reason)
        )
        ctx.conn.commit()
        return {
            "ok": True,
            "status": "pending_approval",
            "approval_id": cur.lastrowid,
            "message": f"Refunds totalling over {policy.CURRENCY}{policy.REFUND_APPROVAL_THRESHOLD:,} per order "
            "need supervisor approval. The request has been filed; NO money has been refunded yet.",
        }

    ctx.conn.execute(
        "INSERT INTO refunds (order_id, amount, reason, kind) VALUES (?, ?, ?, 'refund')", (order["id"], amount, reason)
    )
    ctx.conn.commit()
    return {"ok": True, "status": "refunded", "order_id": order["id"], "amount": amount}


def escalate_to_human(ctx: ToolContext, reason: str, summary: str) -> dict:
    cur = ctx.conn.execute(
        "INSERT INTO tickets (customer_id, reason, summary) VALUES (?, ?, ?)", (ctx.customer_id, reason, summary)
    )
    ctx.conn.commit()
    return {"ok": True, "ticket_id": cur.lastrowid, "message": "A human agent will contact the customer within 24 hours."}


IMPLEMENTATIONS = {
    "list_orders": list_orders,
    "get_order": get_order,
    "cancel_order": cancel_order,
    "change_shipping_address": change_shipping_address,
    "reschedule_delivery": reschedule_delivery,
    "issue_refund": issue_refund,
    "escalate_to_human": escalate_to_human,
}


# Tool calls are short, but each one is a read-check-write sequence (e.g. "refunded so far"
# then "insert refund"), so they run one at a time to keep those checks valid.
write_lock = threading.Lock()


def execute_tool(ctx: ToolContext, name: str, tool_input: dict) -> tuple[dict, bool]:
    """Run one tool call. Returns (result, is_error). Never raises."""
    with write_lock:
        return _execute(ctx, name, tool_input)


def _execute(ctx: ToolContext, name: str, tool_input: dict) -> tuple[dict, bool]:
    fn = IMPLEMENTATIONS.get(name)
    try:
        if fn is None:
            raise ToolError(f"Unknown tool '{name}'.")
        result, is_error, outcome = fn(ctx, **tool_input), False, "ok"
    except policy.PolicyViolation as e:
        result, is_error, outcome = {"ok": False, "error": "policy_violation", "message": str(e)}, True, "policy_violation"
    except (ToolError, TypeError) as e:
        result, is_error, outcome = {"ok": False, "error": "invalid_request", "message": str(e)}, True, "error"
    except Exception as e:  # a real bug: tell the model something went wrong, keep the chat alive
        result, is_error, outcome = {"ok": False, "error": "internal_error", "message": repr(e)}, True, "error"

    ctx.conn.execute(
        "INSERT INTO audit_log (customer_id, tool, input, outcome, detail) VALUES (?, ?, ?, ?, ?)",
        (ctx.customer_id, name, json.dumps(tool_input), outcome, json.dumps(result)[:500]),
    )
    ctx.conn.commit()
    return result, is_error


# --- Supervisor actions (humans only; NOT exposed to the model) ----------------
def decide_approval(conn: sqlite3.Connection, approval_id: int, approve: bool) -> dict:
    with write_lock:
        return _decide(conn, approval_id, approve)


def _decide(conn: sqlite3.Connection, approval_id: int, approve: bool) -> dict:
    row = conn.execute("SELECT * FROM approvals WHERE id = ?", (approval_id,)).fetchone()
    if row is None or row["status"] != "pending":
        raise ToolError(f"Approval {approval_id} is not pending.")
    conn.execute("UPDATE approvals SET status = ? WHERE id = ?", ("approved" if approve else "rejected", approval_id))
    if approve:
        conn.execute(
            "INSERT INTO refunds (order_id, amount, reason, kind) VALUES (?, ?, ?, 'refund')",
            (row["order_id"], row["amount"], f"Approved by supervisor: {row['reason']}"),
        )
    customer = conn.execute("SELECT customer_id FROM orders WHERE id = ?", (row["order_id"],)).fetchone()[0]
    conn.execute(
        "INSERT INTO audit_log (customer_id, tool, input, outcome, detail) VALUES (?, ?, ?, 'ok', '{}')",
        (customer, "supervisor_" + ("approved" if approve else "rejected"),
         json.dumps({"order_id": row["order_id"], "amount": row["amount"]})),
    )
    conn.commit()
    return {"approval_id": approval_id, "status": "approved" if approve else "rejected"}
