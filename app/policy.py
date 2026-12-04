"""The store's written policy, in two forms that are built from the same constants:

1. POLICY_TEXT: plain English that goes into the system prompt, so the model
   knows the rules and can explain them to customers.
2. check_* functions: code that enforces the same rules inside the tools.

Why both? A prompt alone is a *request*; the model usually follows it but can be
talked out of it (prompt injection, a persistent customer, a reasoning slip).
The code checks are the guarantee. The prompt makes the agent helpful; the
code makes it safe. Changing a number below updates both at once.
"""

from datetime import date, timedelta

# --- Policy constants (single source of truth) ----------------------------
CURRENCY = "₹"
REFUND_APPROVAL_THRESHOLD = 5000  # an order's refunds may total this much without a human
REFUND_WINDOW_DAYS = 30  # days after delivery a refund can be requested
RESCHEDULE_MIN_DAYS = 1  # earliest new date: tomorrow
RESCHEDULE_MAX_DAYS = 7  # latest new date: a week from today
MAX_RESCHEDULES = 2  # per order

# Order lifecycle: placed -> processing -> shipped -> out_for_delivery -> delivered
# "Dispatched" means it has left the warehouse (shipped or later).
CANCELLABLE_STATUSES = {"placed", "processing"}
ADDRESS_CHANGEABLE_STATUSES = {"placed", "processing"}
RESCHEDULABLE_STATUSES = {"shipped"}
REFUNDABLE_STATUSES = {"delivered"}


class PolicyViolation(Exception):
    """Raised by a tool when an action would break store policy."""


# --- Enforcement ------------------------------------------------------------
def check_can_cancel(order: dict) -> None:
    if order["status"] not in CANCELLABLE_STATUSES:
        raise PolicyViolation(
            f"Order {order['id']} is '{order['status']}'. Orders can only be cancelled "
            "before dispatch (status placed or processing)."
        )


def check_can_change_address(order: dict) -> None:
    if order["status"] not in ADDRESS_CHANGEABLE_STATUSES:
        raise PolicyViolation(
            f"Order {order['id']} is '{order['status']}'. The address cannot be changed "
            "after dispatch."
        )


def check_can_reschedule(order: dict, new_date: date, today: date) -> None:
    if order["status"] not in RESCHEDULABLE_STATUSES:
        raise PolicyViolation(
            f"Order {order['id']} is '{order['status']}'. Only orders in transit "
            "(status shipped) can be rescheduled."
        )
    if order["reschedule_count"] >= MAX_RESCHEDULES:
        raise PolicyViolation(f"Order {order['id']} has already been rescheduled {MAX_RESCHEDULES} times.")
    earliest = today + timedelta(days=RESCHEDULE_MIN_DAYS)
    latest = today + timedelta(days=RESCHEDULE_MAX_DAYS)
    if not earliest <= new_date <= latest:
        raise PolicyViolation(
            f"New delivery date must be between {earliest.isoformat()} and {latest.isoformat()}."
        )
    if new_date.weekday() == 6:
        raise PolicyViolation("We do not deliver on Sundays.")


def check_can_refund(order: dict, amount: float, already_refunded: float, today: date) -> None:
    if order["status"] not in REFUNDABLE_STATUSES:
        raise PolicyViolation(
            f"Order {order['id']} is '{order['status']}'. Refunds are only for delivered orders "
            "(undelivered orders should be cancelled instead)."
        )
    delivered_on = date.fromisoformat(order["delivered_on"])
    if (today - delivered_on).days > REFUND_WINDOW_DAYS:
        raise PolicyViolation(
            f"Order {order['id']} was delivered on {delivered_on.isoformat()}, more than "
            f"{REFUND_WINDOW_DAYS} days ago. It is outside the refund window."
        )
    if amount <= 0:
        raise PolicyViolation("Refund amount must be positive.")
    remaining = order["total"] - already_refunded
    if amount > remaining + 1e-9:
        raise PolicyViolation(
            f"Refund of {CURRENCY}{amount:,.2f} exceeds the refundable balance of "
            f"{CURRENCY}{remaining:,.2f} for order {order['id']}."
        )


def refund_needs_approval(amount: float, committed: float = 0.0) -> bool:
    """Approval is per order, not per request: splitting a large refund into
    several small ones still needs a human once the total passes the threshold."""
    return committed + amount > REFUND_APPROVAL_THRESHOLD + 1e-9


# --- The written policy (goes into the system prompt) ---------------------
POLICY_TEXT = f"""\
## Store policy

**Cancellations**
- An order can be cancelled only before dispatch (status `placed` or `processing`).
- Cancelling a prepaid order refunds the full amount automatically to the original payment method.
- Once an order is `shipped`, `out_for_delivery` or `delivered` it cannot be cancelled. Offer a refund after delivery instead.

**Address changes**
- Allowed only before dispatch (status `placed` or `processing`). No address changes after dispatch.
- Indian addresses need a 6-digit PIN code.

**Delivery rescheduling**
- Only for orders in transit (status `shipped`). Not once the order is `out_for_delivery`.
- New date must be {RESCHEDULE_MIN_DAYS} to {RESCHEDULE_MAX_DAYS} days from today, never a Sunday.
- At most {MAX_RESCHEDULES} reschedules per order.

**Refunds**
- Only for `delivered` orders, within {REFUND_WINDOW_DAYS} days of delivery.
- Partial refunds are allowed. Total refunds can never exceed the order total.
- A refund is issued immediately if the order's total refunds, including this one and any
  pending requests, stay at or below {CURRENCY}{REFUND_APPROVAL_THRESHOLD:,}. Otherwise it needs
  supervisor approval: the refund tool files the request automatically; tell the customer a
  supervisor will review it (usually within 24 hours). Do not promise it will be approved.
- Never split a refund into smaller ones to avoid approval.
- Filing an approval request is an action too: first tell the customer the amount and that it
  needs supervisor approval, and call the refund tool only after they confirm.

**Escalation to a human**
- Escalate when the customer asks for a human, when they insist on something policy does not
  allow, when you suspect fraud, or when a tool fails in a way you cannot resolve.
"""
