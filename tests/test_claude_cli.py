"""Running on a Claude login instead of the API. The `claude` command is replaced by a fake."""

import json
from types import SimpleNamespace as NS

import pytest

from app import claude_cli, config, db
from app.agent import SupportAgent, make_client


@pytest.fixture
def claude(monkeypatch):
    """Queue answers; records each command and its input."""
    calls, answers = [], []

    def run(command, input, **kwargs):
        calls.append(NS(command=command, input=input, env=kwargs["env"]))
        return NS(stdout=json.dumps({"is_error": False, "usage": {"input_tokens": 5, "output_tokens": 2}, **answers.pop(0)}), stderr="")

    monkeypatch.setattr(claude_cli.subprocess, "run", run)
    return NS(calls=calls, answers=answers)


def step(*tool_calls, reply=""):
    return {"result": json.dumps({"tool_calls": [{"name": n, "args": a} for n, a in tool_calls]} if tool_calls else {"reply": reply})}


def test_our_loop_runs_the_tools(claude, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "paid")
    conn = db.connect(":memory:")
    cancel = ("cancel_order", {"order_id": "ORD-1001", "reason": "mistake"})
    claude.answers += [step(cancel), step(reply="Cancel it?"), step(cancel), step(reply="Done.")]
    agent = SupportAgent(conn, "C001", client=claude_cli.ClaudeCliClient())
    assert agent.chat("cancel ORD-1001").text == "Cancel it?"
    assert agent.chat("yes").text == "Done."
    assert conn.execute("SELECT status FROM orders WHERE id = 'ORD-1001'").fetchone()[0] == "cancelled"
    last = claude.calls[-1]
    assert "[Customer] yes" in last.input and "[Result of cancel_order]" in last.input
    assert last.command[last.command.index("--tools") + 1] == ""  # Claude Code's own tools stay off
    assert "ANTHROPIC_API_KEY" not in last.env  # never bills a key


def test_plan_limit_is_an_outage_not_a_failed_run(claude):
    claude.answers.append({"is_error": True, "result": "You've hit your session limit"})
    agent = SupportAgent(db.connect(":memory:"), "C001", client=claude_cli.ClaudeCliClient())
    assert agent.chat("hi").failure == "api" and "PlanLimit" in agent.last_error


def test_answer_in_the_wrong_format_is_tried_again(claude):
    claude.answers += [{"result": "Sure, I'll look."}, {"result": '```json\n{"reply": "Hello\nthere"}\n```'}]
    reply = SupportAgent(db.connect(":memory:"), "C001", client=claude_cli.ClaudeCliClient()).chat("hi")
    assert reply.text == "Hello\nthere" and reply.model_calls == 2


def test_backend_setting_picks_the_client(monkeypatch):
    monkeypatch.setattr("shutil.which", lambda name: "/bin/claude")
    monkeypatch.setattr(config, "CLAUDE_BACKEND", "cli")
    assert isinstance(make_client(), claude_cli.ClaudeCliClient)
    monkeypatch.setattr("shutil.which", lambda name: None)
    with pytest.raises(ValueError, match="isn't installed"):
        make_client()
    monkeypatch.setattr(config, "CLAUDE_BACKEND", "api")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    assert not isinstance(make_client(), claude_cli.ClaudeCliClient)
