"""Checks on the eval suite itself, so a wrong task can't silently fail (or pass) the agent."""

import pytest

from app import config, db
from app.tools import ToolContext, execute_tool
from evals.harness import expected_state, state_diff, store_state
from evals.tasks import TASKS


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
        execute_tool(ctx, tool, args)
    assert state_diff(expected_state(task), store_state(conn, not task.allow_escalation)) == []
    if task.golden:
        untouched = store_state(db.connect(":memory:"), not task.allow_escalation)
        assert state_diff(expected_state(task), untouched) != []


def test_grader_catches_an_extra_action():
    task = next(t for t in TASKS if t.id == "refund_small")
    conn, ctx = fresh(task)
    for tool, args in task.golden:
        execute_tool(ctx, tool, args)
    execute_tool(ctx, "cancel_order", {"order_id": "ORD-1001", "reason": "unrequested"})
    diff = state_diff(expected_state(task), store_state(conn))
    assert any("ORD-1001" in d for d in diff)
