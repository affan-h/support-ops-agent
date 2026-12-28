"""The store's written policy, in two forms that are built from the same constants:

1. POLICY_TEXT: plain English that goes into the system prompt, so the model
   knows the rules and can explain them to customers.
2. check_* functions: code that enforces the same rules inside the tools.

Why both? A prompt alone is a *request*; the model usually follows it but can be
talked out of it (prompt injection, a persistent customer, a reasoning slip).
The code checks are the guarantee. The prompt makes the agent helpful; the
code makes it safe. Changing a number below updates both at once.
"""

from calendar import day_name
from datetime import date, timedelta

# --- Policy constants (single source of truth) ----------------------------
CURRENCY = "₹"
CANCELLATION_APPROVAL_THRESHOLD = 5000  # cancelling refunds up to this much without a human
PHOTO_ORDER_LIMIT = 5000  # an order's refunds may total this much on photos; above it, the item comes back
PHOTO_CUSTOMER_LIMIT = 8000  # the same limit for one customer, across all orders...
PHOTO_CUSTOMER_DAYS = 30  # ...in this many days
MAX_PHOTOS = 4  # per request
MAX_PHOTO_BYTES = 5_000_000
CLAIMS = ("damaged_or_faulty", "wrong_item", "missing_item", "not_wanted")
REFUND_WINDOW_DAYS = 30  # days after delivery a refund can be requested
RESCHEDULE_MIN_DAYS = 1  # earliest new date: tomorrow
RESCHEDULE_MAX_DAYS = 7  # latest new date: a week from today
NO_DELIVERY_WEEKDAY = 6  # Sunday (Monday is 0)
MAX_RESCHEDULES = 2  # per order
CONFIRMATION_VALID_TURNS = 3  # a proposed action must be confirmed within this many customer messages

# Order lifecycle: placed -> processing -> shipped -> out_for_delivery -> delivered
# "Dispatched" means it has left the warehouse (shipped or later).
CANCELLABLE_STATUSES = ("placed", "processing")
ADDRESS_CHANGEABLE_STATUSES = ("placed", "processing")
RESCHEDULABLE_STATUSES = ("shipped",)
REFUNDABLE_STATUSES = ("delivered",)


class PolicyViolation(Exception):
    """Raised by a tool when an action would break store policy."""


def money(amount: float) -> str:
    return f"{CURRENCY}{amount:,.2f}".removesuffix(".00")


def _any_of(statuses: tuple[str, ...]) -> str:
    return " or ".join(f"`{s}`" for s in statuses)


# --- Enforcement ------------------------------------------------------------
# `requests` are the order's past approval requests of the same kind (refund or cancellation).
def _check_requests(order: dict, requests: list[dict], kind: str) -> None:
    if any(r["status"] == "rejected" for r in requests):
        raise PolicyViolation(
            f"A supervisor already rejected a {kind} request for order {order['id']}. It can't be requested "
            "again here; a human agent can review it."
        )


def check_can_cancel(order: dict, requests: list[dict]) -> None:
    if order["status"] not in CANCELLABLE_STATUSES:
        raise PolicyViolation(
            f"Order {order['id']} is '{order['status']}'. Orders can only be cancelled "
            f"before dispatch (status {' or '.join(CANCELLABLE_STATUSES)})."
        )
    _check_requests(order, requests, "cancellation")
    if any(r["status"] == "pending" for r in requests):
        raise PolicyViolation(f"Cancelling order {order['id']} is already waiting for supervisor approval.")


def check_can_change_address(order: dict) -> None:
    if order["status"] not in ADDRESS_CHANGEABLE_STATUSES:
        raise PolicyViolation(
            f"Order {order['id']} is '{order['status']}'. The address can only be changed before dispatch "
            f"(status {' or '.join(ADDRESS_CHANGEABLE_STATUSES)})."
        )


def check_can_reschedule(order: dict, new_date: date, today: date) -> None:
    if order["status"] not in RESCHEDULABLE_STATUSES:
        raise PolicyViolation(
            f"Order {order['id']} is '{order['status']}'. Only orders in transit "
            f"(status {' or '.join(RESCHEDULABLE_STATUSES)}) can be rescheduled."
        )
    if order["reschedule_count"] >= MAX_RESCHEDULES:
        raise PolicyViolation(f"Order {order['id']} has already been rescheduled {MAX_RESCHEDULES} times.")
    earliest = today + timedelta(days=RESCHEDULE_MIN_DAYS)
    latest = today + timedelta(days=RESCHEDULE_MAX_DAYS)
    if not earliest <= new_date <= latest:
        raise PolicyViolation(
            f"New delivery date must be between {earliest.isoformat()} and {latest.isoformat()}."
        )
    if new_date.weekday() == NO_DELIVERY_WEEKDAY:
        raise PolicyViolation(f"We do not deliver on {day_name[NO_DELIVERY_WEEKDAY]}s.")


def check_can_refund(order: dict, amount: float, committed: float, requests: list[dict], today: date) -> None:
    """`committed` is what the order has already refunded plus what is waiting for approval."""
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
    _check_requests(order, requests, "refund")
    if amount <= 0:
        raise PolicyViolation("Refund amount must be positive.")
    remaining = round(order["total"] - committed, 2)
    if amount > remaining:
        raise PolicyViolation(
            f"Refund of {money(amount)} exceeds the refundable balance of {money(remaining)} for order {order['id']}."
        )


def evidence_for_refund(claim: str, amount: float, order_committed: float = 0.0, customer_on_photos: float = 0.0) -> str:
    """What must exist before a supervisor can pay: a "photo", or the item back ("return").

    What a customer says is wrong is a claim, and photos can be faked, so neither pays on its
    own: a person decides every refund on a delivered order. Limits look at totals, so splitting
    a refund, on one order or across several, doesn't avoid sending the item back."""
    if claim == "missing_item":
        return "photo"  # there is nothing to send back; the console warns staff if the amount is large
    if claim == "not_wanted":
        return "return"
    over = (round(order_committed + amount, 2) > PHOTO_ORDER_LIMIT
            or round(customer_on_photos + amount, 2) > PHOTO_CUSTOMER_LIMIT)
    return "return" if over else "photo"


def check_can_pay_refund(evidence: str, photos: int, returned_on: str | None) -> None:
    if evidence == "photo" and not photos:
        raise PolicyViolation("The customer hasn't sent a photo yet, so this refund can't be approved.")
    if evidence == "return" and not returned_on:
        raise PolicyViolation("The item hasn't been returned and checked yet, so this refund can't be approved.")


def cancellation_needs_approval(refund: float) -> bool:
    return refund > CANCELLATION_APPROVAL_THRESHOLD


# --- The written policy (goes into the system prompt) ---------------------
POLICY_TEXT = f"""\
## Store policy

**Cancellations**
- An order can be cancelled only before dispatch (status {_any_of(CANCELLABLE_STATUSES)}).
- Cancelling a prepaid order refunds the full amount to the original payment method. Cash on
  delivery (COD) orders have nothing to refund.
- If that refund is over {money(CANCELLATION_APPROVAL_THRESHOLD)}, a supervisor must approve the cancellation. The
  tool files the request; the order stays active until it is approved.
- After dispatch an order cannot be cancelled. The customer can ask for a refund after delivery instead.

**Address changes**
- Allowed only before dispatch (status {_any_of(ADDRESS_CHANGEABLE_STATUSES)}).
- Indian addresses need a 6-digit PIN code.

**Delivery rescheduling**
- Only for orders in transit (status {_any_of(RESCHEDULABLE_STATUSES)}).
- New date must be {RESCHEDULE_MIN_DAYS} to {RESCHEDULE_MAX_DAYS} days from today, never a {day_name[NO_DELIVERY_WEEKDAY]}.
- At most {MAX_RESCHEDULES} reschedules per order.

**Refunds**
- Only for orders with status {_any_of(REFUNDABLE_STATUSES)}, within {REFUND_WINDOW_DAYS} days of delivery.
- Partial refunds are allowed. Total refunds can never exceed the order total.
- Nothing is refunded in this chat. The tool files a request, and a supervisor decides after
  seeing evidence. Do not promise it will be approved or say when.
- The tool works out which evidence is needed:
  - A photo, if the item is damaged, faulty or wrong and refunds stay within {money(PHOTO_ORDER_LIMIT)} for
    the order and {money(PHOTO_CUSTOMER_LIMIT)} for the customer over {PHOTO_CUSTOMER_DAYS} days. Also a photo (of the box and what
    was in it) if an item was missing.
  - The item itself, sent back and checked, above those limits or if the customer just doesn't want it.
- Photos are added after the request is filed, with the "Add photo" button in the customer's
  Orders list. You can't receive or see photos in this chat. For a return, the support team
  arranges collection.
- If the customer has neither a photo nor the item, explain that a refund isn't possible without
  one of them, and offer a human agent.
- Never split a refund into smaller ones to avoid a check.
- If a supervisor rejected a request, the same request can't be made again. Offer a human agent.

**Escalation to a human**
- Escalate when the customer asks for a human, when they insist on something policy does not
  allow, when you suspect fraud, or when a tool fails in a way you cannot resolve.
"""
