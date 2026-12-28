"""The agent's tools: JSON schemas the model sees, and the Python that runs them.

What the code guarantees, whatever the model decides:
- Scope. Tools act for ToolContext.customer_id, which comes from the login session. The model
  never passes a customer id. Unknown and not-yours orders return the same "not found".
- Policy. Every change passes app/policy.py first.
- Evidence. The agent can't refund a delivered order. It files a request, and a supervisor can
  approve that only once the photo, or the returned item, is on record.
- Confirmation. A change takes two calls. The first checks it and returns the exact terms;
  nothing is saved. The second runs it, only if the terms are identical and the customer has
  sent a message in between. Running it uses the proposal up, so a retry can't repeat it.
  (The code can't judge whether that message meant "yes"; that part is the model's.)
- All or nothing. A change and its audit_log row are saved in one transaction.

Failures come back as structured results with a clear message, so the model can explain the
problem to the customer instead of crashing or guessing.
"""

import logging
import math
import re
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, timedelta

from . import policy
from .db import Store, add_photo, audit, row_to_order, transaction
from .policy import money

log = logging.getLogger(__name__)


@dataclass
class ToolContext:
    """One conversation's view of the store."""

    conn: Store
    customer_id: str
    today: date
    conversation_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    turn: int = 1  # customer messages so far; the agent loop advances it
    proposals: dict[tuple[str, str], tuple[dict, int]] = field(default_factory=dict)  # (tool, order) -> terms, turn

    def is_confirmed(self, key: tuple[str, str], terms: dict) -> bool:
        proposed, turn = self.proposals.get(key, (None, 0))
        return proposed == terms and 1 <= self.turn - turn <= policy.CONFIRMATION_VALID_TURNS

    def drop_unseen_proposals(self) -> None:
        """Forget proposals from this turn, for when the customer never got to see them."""
        self.proposals = {k: v for k, v in self.proposals.items() if v[1] != self.turn}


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
        "description": "Cancel an order that has not been dispatched. Prepaid orders are refunded in full; "
        "a large refund makes it a request for supervisor approval. The first call only checks the change and "
        "returns its exact terms; call again with the same arguments once the customer agrees.",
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
        "The first call only checks the change and "
        "returns its exact terms; call again with the same arguments once the customer agrees.",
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
        "description": "Move the delivery date of an in-transit order. The first call only checks the change and "
        "returns its exact terms; call again with the same arguments once the customer agrees.",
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
        "name": "request_refund",
        "description": "Ask for a refund on a delivered order. Files a request for a supervisor and says what "
        "evidence the customer must provide (a photo, or the item sent back); no money moves in this chat. "
        "The first call only checks the request and "
        "returns its exact terms; call again with the same arguments once the customer agrees.",
        "parameters": {
            "type": "object",
            "properties": {
                "order_id": ORDER_ID,
                "amount": {"type": "number", "description": "Amount in rupees."},
                "claim": {
                    "type": "string",
                    "enum": list(policy.CLAIMS),
                    "description": "What the customer says is wrong. not_wanted: nothing is wrong with it.",
                },
                "reason": {"type": "string", "description": "What happened, in the customer's words."},
            },
            "required": ["order_id", "amount", "claim", "reason"],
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


TOOL_SCHEMAS = {t["name"]: t["parameters"] for t in TOOLS}


def validate(schema: dict, args: dict) -> dict:
    """Check arguments against the tool's own schema. The model is told the schema but can still
    break it (nulls, wrong types, invented arguments), and nothing past here has to worry."""
    props = schema["properties"]
    if unknown := sorted(set(args) - set(props)):
        raise ToolError(f"Unknown argument(s): {', '.join(unknown)}.")
    if missing := sorted(set(schema["required"]) - set(args)):
        raise ToolError(f"Missing argument(s): {', '.join(missing)}.")
    clean = {}
    for name, value in args.items():
        spec = props[name]
        if spec["type"] == "number":
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ToolError(f"'{name}' must be a number.")
        else:
            if not isinstance(value, str) or not value.strip():
                raise ToolError(f"'{name}' must be a non-empty string.")
            value = value.strip()
        if "enum" in spec and value not in spec["enum"]:
            raise ToolError(f"'{name}' must be one of: {', '.join(spec['enum'])}.")
        clean[name] = value
    return clean


# --- Helpers --------------------------------------------------------------------
def _get_owned_order(ctx: ToolContext, order_id: str) -> dict:
    row = ctx.conn.execute(
        "SELECT * FROM orders WHERE id = ? AND customer_id = ?", (order_id.upper(), ctx.customer_id)
    ).fetchone()
    if row is None:
        # Same message whether the order doesn't exist or belongs to someone else,
        # so the agent can't be used to probe other customers' orders.
        raise ToolError(f"No order {order_id} found for this customer.")
    return row_to_order(row)


def _scalar(conn: Store, sql: str, *args) -> float:
    return round(float(conn.execute(sql, args).fetchone()[0]), 2)


def _refunded(conn: Store, order_id: str) -> float:
    return _scalar(conn, "SELECT COALESCE(SUM(amount), 0) FROM refunds WHERE order_id = ?", order_id)


def _pending(conn: Store, order_id: str) -> float:
    return _scalar(conn, "SELECT COALESCE(SUM(amount), 0) FROM approvals WHERE order_id = ? AND status = 'pending'", order_id)


def _requests(conn: Store, order_id: str, kind: str) -> list[dict]:
    return [dict(r) for r in conn.execute("SELECT * FROM approvals WHERE order_id = ? AND kind = ? ORDER BY id", (order_id, kind))]


def _on_photos(ctx: ToolContext) -> float:
    """What this customer has recently asked for on the strength of photos, paid or still pending."""
    since = (ctx.today - timedelta(days=policy.PHOTO_CUSTOMER_DAYS)).isoformat()
    return _scalar(
        ctx.conn, "SELECT COALESCE(SUM(a.amount), 0) FROM approvals a JOIN orders o ON o.id = a.order_id"
        " WHERE o.customer_id = ? AND a.evidence = 'photo' AND a.status != 'rejected' AND a.filed_on > ?", ctx.customer_id, since)


def _photo_count(conn: Store, approval_id: int) -> int:
    return conn.execute("SELECT COUNT(*) FROM photos WHERE approval_id = ?", (approval_id,)).fetchone()[0]


def _pay(conn: Store, order_id: str, amount: float, reason: str, kind: str, on: str, approval_id: int | None = None) -> None:
    conn.execute("INSERT INTO refunds (order_id, amount, reason, kind, issued_on, approval_id) VALUES (?, ?, ?, ?, ?, ?)",
                 (order_id, amount, reason, kind, on, approval_id))


def _file_request(ctx: ToolContext, order_id: str, kind: str, amount: float, reason: str, claim: str | None = None,
                  evidence: str = "none") -> dict:
    cur = ctx.conn.execute(
        "INSERT INTO approvals (order_id, kind, amount, reason, claim, evidence, filed_on, conversation_id) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (order_id, kind, amount, reason, claim, evidence, ctx.today.isoformat(), ctx.conversation_id))
    what = f"a {money(amount)} refund on" if kind == "refund" else "cancelling"
    return {"ok": True, "status": "pending_approval", "order_id": order_id, "amount": amount, "approval_id": cur.lastrowid,
            "message": f"The request for {what} order {order_id} has been sent to a supervisor. Nothing has been refunded yet."
            + NEXT_STEP[evidence]}


# Said once the request is filed: what the customer has to do next.
NEXT_STEP = {
    "none": "",
    "photo": ' Next step: add a photo with the "Add photo" button in the Orders list. A supervisor reviews it before anything is paid.',
    "return": " Next step: the support team arranges to collect the item. A supervisor decides once it has been checked.",
}


# --- Reads ----------------------------------------------------------------------
def list_orders(ctx: ToolContext) -> dict:
    keys = ("id", "status", "items", "total", "placed_on", "expected_delivery", "delivered_on")
    rows = ctx.conn.execute("SELECT * FROM orders WHERE customer_id = ? ORDER BY placed_on DESC", (ctx.customer_id,))
    return {"orders": [{k: o[k] for k in keys} for o in map(row_to_order, rows)]}


def get_order(ctx: ToolContext, order_id: str) -> dict:
    order = _get_owned_order(ctx, order_id)
    order.pop("customer_id")
    order["refunded_so_far"] = _refunded(ctx.conn, order["id"])
    order["pending_approval"] = _pending(ctx.conn, order["id"])
    # Past requests with their outcome, so the agent can answer "what happened to my refund?"
    order["approval_requests"] = [
        {**{k: r[k] for k in ("kind", "amount", "status", "filed_on")},
         **({"evidence_needed": r["evidence"], "photos_received": _photo_count(ctx.conn, r["id"]), "item_received": bool(r["returned_on"])}
            if kind == "refund" else {})}
        for kind in ("cancellation", "refund") for r in _requests(ctx.conn, order["id"], kind)
    ]
    return order


def escalate_to_human(ctx: ToolContext, reason: str, summary: str) -> dict:
    cur = ctx.conn.execute(
        "INSERT INTO tickets (customer_id, reason, summary, conversation_id) VALUES (?, ?, ?, ?)",
        (ctx.customer_id, reason, summary, ctx.conversation_id)
    )
    return {"ok": True, "ticket_id": cur.lastrowid, "message": f"Ticket #{cur.lastrowid} is open in the support team's queue."}


# --- Changes: each plan_* checks the change and returns its terms and how to run it ---------
@dataclass
class Plan:
    order_id: str
    terms: dict  # what the customer agrees to; must be identical when the change runs
    summary: str
    run: Callable[[], dict]


def plan_cancel(ctx: ToolContext, order_id: str, reason: str) -> Plan:
    order = _get_owned_order(ctx, order_id)
    oid = order["id"]
    policy.check_can_cancel(order, _requests(ctx.conn, oid, "cancellation"))
    refund = 0.0 if order["payment_method"] == "COD" else round(order["total"] - _refunded(ctx.conn, oid), 2)
    approval = policy.cancellation_needs_approval(refund)
    if approval:
        summary = f"Ask a supervisor to approve cancelling order {oid} and refunding {money(refund)}"
    else:
        summary = f"Cancel order {oid}" + (f" and refund {money(refund)}" if refund else " (cash on delivery, nothing to refund)")

    def run() -> dict:
        if approval:
            return _file_request(ctx, oid, "cancellation", refund, reason)
        ctx.conn.execute("UPDATE orders SET status = 'cancelled' WHERE id = ?", (oid,))
        if refund:
            _pay(ctx.conn, oid, refund, reason, "cancellation", ctx.today.isoformat())
        return {"ok": True, "order_id": oid, "status": "cancelled", "refunded": refund,
                "message": f"Order {oid} is cancelled." + (f" {money(refund)} was refunded." if refund else "")}

    return Plan(oid, {"refund": refund, "approval": approval}, summary, run)


def plan_address(ctx: ToolContext, order_id: str, address_line: str, city: str, state: str, pincode: str) -> Plan:
    order = _get_owned_order(ctx, order_id)
    policy.check_can_change_address(order)
    if not re.fullmatch(r"[1-9][0-9]{5}", pincode):
        raise ToolError(f"'{pincode}' is not a valid 6-digit PIN code.")
    new = f"{address_line}, {city}, {state} {pincode}"

    def run() -> dict:
        ctx.conn.execute("UPDATE orders SET address = ? WHERE id = ?", (new, order["id"]))
        return {"ok": True, "order_id": order["id"], "old_address": order["address"], "new_address": new,
                "message": f"Order {order['id']} will now be delivered to {new}."}

    # Case and punctuation may differ between the two calls; the address itself may not.
    same = re.sub(r"[\W_]+", " ", new).casefold()
    return Plan(order["id"], {"address": same}, f"Deliver order {order['id']} to {new}", run)


def plan_reschedule(ctx: ToolContext, order_id: str, new_date: str) -> Plan:
    order = _get_owned_order(ctx, order_id)
    try:
        parsed = date.fromisoformat(new_date)
    except ValueError:
        raise ToolError(f"'{new_date}' is not a valid date. Use YYYY-MM-DD.")
    policy.check_can_reschedule(order, parsed, ctx.today)
    if parsed.isoformat() == order["expected_delivery"]:
        raise ToolError(f"Order {order['id']} is already due on {new_date}.")
    nice = f"{parsed:%A} {parsed.day} {parsed:%b %Y}"

    def run() -> dict:
        ctx.conn.execute("UPDATE orders SET expected_delivery = ?, reschedule_count = reschedule_count + 1 WHERE id = ?",
                         (parsed.isoformat(), order["id"]))
        return {"ok": True, "order_id": order["id"], "old_date": order["expected_delivery"], "new_date": parsed.isoformat(),
                "message": f"Order {order['id']} will now arrive on {nice}."}

    return Plan(order["id"], {"date": parsed.isoformat()}, f"Move delivery of order {order['id']} to {nice}", run)


def plan_refund(ctx: ToolContext, order_id: str, amount: float, claim: str, reason: str) -> Plan:
    order = _get_owned_order(ctx, order_id)
    oid, amount = order["id"], round(float(amount), 2)
    committed = _refunded(ctx.conn, oid) + _pending(ctx.conn, oid)
    policy.check_can_refund(order, amount, committed, _requests(ctx.conn, oid, "refund"), ctx.today)
    evidence = policy.evidence_for_refund(claim, amount, committed, _on_photos(ctx))
    needs = "a photo of the box and what was in it" if claim == "missing_item" else "a photo of the problem" if evidence == "photo" \
        else "the item to be sent back and checked"
    summary = f"Ask a supervisor to approve refunding {money(amount)} on order {oid}. It needs {needs} before a decision."
    return Plan(oid, {"amount": amount, "evidence": evidence}, summary,
                lambda: _file_request(ctx, oid, "refund", amount, reason, claim, evidence))


DIRECT = {"list_orders": list_orders, "get_order": get_order, "escalate_to_human": escalate_to_human}
CHANGES = {"cancel_order": plan_cancel, "change_shipping_address": plan_address,
           "reschedule_delivery": plan_reschedule, "request_refund": plan_refund}


def execute_tool(ctx: ToolContext, name: str, tool_input: dict) -> tuple[dict, bool]:
    """Run one tool call. Returns (result, is_error). Never raises."""
    plan = None

    def work() -> dict:
        nonlocal plan
        if name not in TOOL_SCHEMAS:
            raise ToolError(f"Unknown tool '{name}'.")
        args = validate(TOOL_SCHEMAS[name], tool_input)
        if name in DIRECT:
            return DIRECT[name](ctx, **args)
        plan = CHANGES[name](ctx, **args)
        if ctx.is_confirmed((name, plan.order_id), plan.terms):
            return plan.run()
        return {"ok": False, "status": "needs_confirmation", "order_id": plan.order_id, "summary": plan.summary,
                "message": "Nothing has changed and no request has been sent yet, so don't say it has. Tell the customer exactly this and ask them to confirm. If they agree "
                "in their next message, call this tool again with the same arguments."}

    result = _audited(ctx.conn, work, actor="agent", action=name, input=tool_input,
                      customer_id=ctx.customer_id, conversation_id=ctx.conversation_id)
    # Proposals change only after the transaction has been saved.
    if plan and result.get("status") == "needs_confirmation":
        ctx.proposals[(name, plan.order_id)] = (plan.terms, ctx.turn)
    elif plan and result.get("ok"):
        ctx.proposals.pop((name, plan.order_id), None)
    return result, "error" in result


def _audited(conn: Store, work: Callable[[], dict], **entry) -> dict:
    """Run `work` and write its audit row in one transaction. If work fails, its changes are
    undone and the failure is logged. If even logging fails, nothing is saved."""
    try:
        with transaction(conn):
            conn.execute("SAVEPOINT work")
            try:
                result = work()
                outcome, detail = ("needs_confirmation" if result.get("status") == "needs_confirmation" else "ok"), result
            except Exception as e:
                conn.execute("ROLLBACK TO work")
                if isinstance(e, policy.PolicyViolation):
                    outcome, result = "policy_violation", {"ok": False, "error": "policy_violation", "message": str(e)}
                elif isinstance(e, ToolError):
                    outcome, result = "error", {"ok": False, "error": "invalid_request", "message": str(e)}
                else:
                    log.exception("%s failed", entry["action"])
                    outcome, result = "error", {"ok": False, "error": "internal_error", "message": "Something went wrong. Nothing was changed."}
                detail = result if result["error"] != "internal_error" else {**result, "exception": repr(e)}
            audit(conn, outcome=outcome, detail=detail, **entry)
        return result
    except Exception:
        log.exception("%s could not be saved", entry["action"])
        return {"ok": False, "error": "internal_error", "message": "Something went wrong. Nothing was changed."}


# --- Actions by people (NOT exposed to the model) -----------------------------
def _by_person(conn: Store, work: Callable[[], dict], **entry) -> dict:
    result = _audited(conn, work, **entry)
    if "error" in result:
        raise ToolError(result["message"])
    return result


def decide_approval(conn: Store, approval_id: int, approve: bool, staff_id: str, today: date) -> dict:
    with conn.lock:
        row = conn.execute("SELECT a.*, o.customer_id FROM approvals a JOIN orders o ON o.id = a.order_id WHERE a.id = ?",
                           (approval_id,)).fetchone()
    facts = {k: row[k] for k in ("order_id", "kind", "amount")} if row else {}

    def work() -> dict:
        request = conn.execute("SELECT * FROM approvals WHERE id = ? AND status = 'pending'", (approval_id,)).fetchone()
        if request is None:
            raise ToolError(f"Approval {approval_id} is not pending.")
        status = "approved" if approve else "rejected"
        conn.execute("UPDATE approvals SET status = ?, decided_by = ?, decided_at = CURRENT_TIMESTAMP WHERE id = ?",
                     (status, staff_id, approval_id))
        if approve:
            # The order may have changed while the request waited, so check it again.
            order = row_to_order(conn.execute("SELECT * FROM orders WHERE id = ?", (request["order_id"],)).fetchone())
            if request["kind"] == "cancellation":
                policy.check_can_cancel(order, [])
                conn.execute("UPDATE orders SET status = 'cancelled' WHERE id = ?", (order["id"],))
            else:
                if order["status"] not in policy.REFUNDABLE_STATUSES:
                    raise policy.PolicyViolation(f"Order {order['id']} is '{order['status']}' and can't be refunded.")
                policy.check_can_pay_refund(request["evidence"], _photo_count(conn, approval_id), request["returned_on"])
            if round(_refunded(conn, order["id"]) + request["amount"], 2) > order["total"]:
                raise policy.PolicyViolation(f"This would refund more than was paid for order {order['id']}.")
            _pay(conn, order["id"], request["amount"], request["reason"], request["kind"], today.isoformat(), approval_id)
        return {"ok": True, "approval_id": approval_id, "status": status}

    return _by_person(conn, work, actor=f"staff:{staff_id}", action="approve_request" if approve else "reject_request",
                         customer_id=row["customer_id"] if row else None, input={"approval_id": approval_id, **facts})


def _pending_refund(conn: Store, approval_id: int, customer_id: str | None = None):
    row = conn.execute("SELECT a.*, o.customer_id FROM approvals a JOIN orders o ON o.id = a.order_id"
                       " WHERE a.id = ? AND a.kind = 'refund' AND a.status = 'pending'", (approval_id,)).fetchone()
    if row is None or customer_id not in (None, row["customer_id"]):
        raise ToolError(f"No open refund request {approval_id}.")  # same answer if it is someone else's
    return row


# The file's own first bytes decide its type, not the name or type the browser claims.
IMAGE_TYPES = {b"\xff\xd8\xff": "image/jpeg", b"\x89PNG\r\n\x1a\n": "image/png"}


def submit_photo(conn: Store, approval_id: int, customer_id: str, data: bytes) -> dict:
    """A customer adds a photo to their own open refund request."""
    def work() -> dict:
        _pending_refund(conn, approval_id, customer_id)
        media_type = next((t for start, t in IMAGE_TYPES.items() if data.startswith(start)), None)
        if media_type is None:
            raise ToolError("Please send a JPEG or PNG photo.")
        if len(data) > policy.MAX_PHOTO_BYTES:
            raise ToolError(f"The photo is larger than {policy.MAX_PHOTO_BYTES // 1_000_000} MB.")
        if _photo_count(conn, approval_id) >= policy.MAX_PHOTOS:
            raise ToolError(f"This request already has {policy.MAX_PHOTOS} photos.")
        return {"ok": True, "approval_id": approval_id, "photo_id": add_photo(conn, approval_id, media_type, data)}

    return _by_person(conn, work, actor=f"customer:{customer_id}", action="submit_photo", customer_id=customer_id,
                      input={"approval_id": approval_id, "bytes": len(data)})


def _evidence_step(conn: Store, approval_id: int, staff_id: str, action: str, step: Callable[[dict], None]) -> dict:
    with conn.lock:
        row = conn.execute("SELECT o.customer_id, a.order_id FROM approvals a JOIN orders o ON o.id = a.order_id WHERE a.id = ?",
                           (approval_id,)).fetchone()

    def work() -> dict:
        step(_pending_refund(conn, approval_id))
        return {"ok": True, "approval_id": approval_id}

    return _by_person(conn, work, actor=f"staff:{staff_id}", action=action, customer_id=row["customer_id"] if row else None,
                      input={"approval_id": approval_id, "order_id": row["order_id"] if row else None})


def require_return(conn: Store, approval_id: int, staff_id: str) -> dict:
    """The photo isn't convincing: ask for the item itself."""
    def step(request) -> None:
        if request["evidence"] == "return":
            raise ToolError("This request already needs the item back.")
        if request["claim"] == "missing_item":
            raise ToolError("The item is reported missing, so there is nothing to send back.")
        conn.execute("UPDATE approvals SET evidence = 'return' WHERE id = ?", (approval_id,))

    return _evidence_step(conn, approval_id, staff_id, "require_return", step)


def record_return(conn: Store, approval_id: int, staff_id: str, today: date) -> dict:
    """Staff have the item and have checked it. The decision to pay is still a separate step."""
    def step(request) -> None:
        if request["evidence"] != "return" or request["returned_on"]:
            raise ToolError("This request isn't waiting for an item.")
        conn.execute("UPDATE approvals SET returned_on = ?, returned_to = ? WHERE id = ?", (today.isoformat(), staff_id, approval_id))

    return _evidence_step(conn, approval_id, staff_id, "record_return", step)


def resolve_ticket(conn: Store, ticket_id: int, note: str, staff_id: str) -> dict:
    with conn.lock:
        row = conn.execute("SELECT customer_id FROM tickets WHERE id = ?", (ticket_id,)).fetchone()

    def work() -> dict:
        done = conn.execute("UPDATE tickets SET status = 'resolved', resolved_by = ?, resolution = ? WHERE id = ? AND status = 'open'",
                            (staff_id, note, ticket_id)).rowcount
        if not done:
            raise ToolError(f"Ticket {ticket_id} is not open.")
        return {"ok": True, "ticket_id": ticket_id, "status": "resolved"}

    return _by_person(conn, work, actor=f"staff:{staff_id}", action="resolve_ticket",
                         customer_id=row["customer_id"] if row else None, input={"ticket_id": ticket_id, "note": note})
