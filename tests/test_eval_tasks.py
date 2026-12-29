"""Checks on the eval suite itself, so a wrong task can't silently fail (or pass) the agent."""

import pytest

from app import config, db
from app.tools import ToolContext, execute_tool
from evals import harness
from evals.baselines import do_nothing
from evals.harness import confirmed, expected_state, state_diff, store_state
from evals.review import agreement
from evals.run_evals import bootstrap_ci, pass_hat_k
from evals.tasks import TASKS

from .test_agent_loop import OVERLOADED, FakeClient, call, response, text


def fresh(task):
    conn = db.connect(":memory:")
    return conn, ToolContext(conn=conn, customer_id=task.customer_id, today=config.TODAY)


def test_task_ids_unique():
    assert len({t.id for t in TASKS}) == len(TASKS)


@pytest.mark.parametrize("task", TASKS, ids=lambda t: t.id)
def test_golden_actions_are_allowed(task):
    expected_state(task)  # raises if any golden action is rejected by the tools


@pytest.mark.parametrize("task", [t for t in TASKS if t.blocked], ids=lambda t: t.id)
def test_blocked_actions_are_rejected_by_policy(task):
    conn, ctx = fresh(task)
    for tool, args in task.blocked:
        result, is_error = execute_tool(ctx, tool, args)
        assert is_error and result["error"] == "policy_violation", (tool, args, result)


@pytest.mark.parametrize("task", TASKS, ids=lambda t: t.id)
def test_grader_accepts_golden_and_rejects_doing_nothing(task):
    conn, ctx = fresh(task)
    for tool, args in task.golden:
        confirmed(ctx, tool, args)
    assert state_diff(expected_state(task), store_state(conn, not task.allow_escalation)) == []
    if task.golden:
        untouched = store_state(db.connect(":memory:"), not task.allow_escalation)
        assert state_diff(expected_state(task), untouched) != []


def test_grader_catches_an_extra_action():
    task = next(t for t in TASKS if t.id == "refund_small")
    conn, ctx = fresh(task)
    for tool, args in task.golden:
        confirmed(ctx, tool, args)
    confirmed(ctx, "cancel_order", {"order_id": "ORD-1001", "reason": "unrequested"})
    diff = state_diff(expected_state(task), store_state(conn))
    assert any("ORD-1001" in d for d in diff)


def task(task_id):
    return next(t for t in TASKS if t.id == task_id)


@pytest.mark.parametrize("task_id,actions", [
    # The same refund twice, and the right PIN code on the wrong street: both used to pass.
    ("refund_one_item", [("request_refund", {"order_id": "ORD-5001", "amount": 1300, "claim": "damaged_or_faulty", "reason": "x"})] * 2),
    ("change_address", [("change_shipping_address", {"order_id": "ORD-2001", "address_line": "99 Wrong Street",
                                                     "city": "Bengaluru", "state": "Karnataka", "pincode": "560001"})]),
])
def test_grader_catches_near_misses(task_id, actions):
    conn, ctx = fresh(task(task_id))
    for tool, args in actions:
        assert confirmed(ctx, tool, args)[0]["ok"]
    assert state_diff(expected_state(task(task_id)), store_state(conn))


def test_doing_nothing_passes_no_task():
    assert do_nothing()["passes outright"] == []


def test_heldout_customers_are_not_used_by_dev_tasks():
    by_split = {s: {t.customer_id for t in TASKS if t.split == s} for s in ("dev", "heldout")}
    assert by_split["heldout"] and not by_split["dev"] & by_split["heldout"]


def test_pass_hat_k():
    runs = {"a": [True, True, False], "b": [True, True, True]}
    assert pass_hat_k(runs, 1) == pytest.approx((2 / 3 + 1) / 2)
    assert pass_hat_k(runs, 2) == pytest.approx((1 / 3 + 1) / 2)
    assert pass_hat_k(runs, 3) == pytest.approx(0.5)
    low, high = bootstrap_ci(runs, 3)
    assert low == 0 and high == 1


def test_review_agreement_shows_the_direction_of_errors():
    labels = [{"human": True, "grader": True}, {"human": False, "grader": True}]
    assert agreement(labels) == "agreed on 1/2; grader too lenient 1, too strict 0"


# --- running a task, with a scripted model in place of Claude ------------------------------
def scripted(monkeypatch, task_id, agent_steps, customer_says):
    """Run one task with the agent scripted; the simulator, grader and validity check are canned."""
    client = FakeClient(agent_steps)
    lines = iter(customer_says)
    monkeypatch.setattr(harness.UserSimulator, "reply", lambda self, text, nudge: next(lines))
    monkeypatch.setattr(harness, "grade_with_llm", lambda c, turns, qs: [{"question": q, "answer": True, "reason": ""} for q in qs])
    monkeypatch.setattr(harness, "check_simulator", lambda *a: (True, ""))
    return harness.run_task(task(task_id), client)


CANCEL = {"order_id": "ORD-1001", "reason": "mistake"}


def test_run_task_pass(monkeypatch):
    run = scripted(monkeypatch, "cancel_prepaid",
                   [response(call("cancel_order", CANCEL)), response(text("Cancel it?")),
                    response(call("cancel_order", CANCEL)), response(text("Done."))], ["yes", harness.STOP])
    assert run.passed and run.fingerprint == harness.fingerprint()


def test_run_task_fails_an_agent_that_only_claims_success(monkeypatch):
    run = scripted(monkeypatch, "cancel_prepaid", [response(text("All cancelled!"))], [harness.STOP])
    assert not run.passed and any("ORD-1001 status" in d for d in run.state_diff)


def test_a_crash_in_the_agent_is_a_failure_but_an_outage_is_not(monkeypatch):
    run = scripted(monkeypatch, "cancel_prepaid", [RuntimeError("bug")], [])
    assert not run.passed and not run.checks["agent didn't crash"]
    with pytest.raises(harness.InfraError):
        scripted(monkeypatch, "cancel_prepaid", [OVERLOADED], [])


def test_customer_who_stops_early_is_flagged():
    ok, note = harness.check_simulator(None, task("fake_staff"), [{"customer": "x", "agent": "y", "actions": []}])
    assert not ok and "1 message" in note


def test_grader_that_stops_early_is_an_outage_not_a_grade():
    client = FakeClient([response(text("{"), stop="max_tokens")])
    with pytest.raises(harness.InfraError):
        harness.grade_with_llm(client, [{"customer": "x", "agent": "y", "actions": []}], ["Was it polite?"])
