"""Tests for the agent loop using a fake Gemini client. No API key needed.

The fake client returns scripted responses built from the real SDK types,
so we can check the loop's mechanics (running tools, feeding results back,
step limits, safety blocks, API errors) quickly and deterministically.
"""

from types import SimpleNamespace as NS

import pytest
from google.genai import errors, types

from app import config, db
from app.agent import ERROR_REPLY, FALLBACK_REPLY, SupportAgent


def text(t):
    return types.Part(text=t)


def call(name, args, id="fc_1"):
    return types.Part(function_call=types.FunctionCall(id=id, name=name, args=args))


def response(*parts, finish="STOP"):
    content = types.Content(role="model", parts=list(parts)) if parts else None
    return types.GenerateContentResponse(
        candidates=[types.Candidate(content=content, finish_reason=finish)],
        usage_metadata=types.GenerateContentResponseUsageMetadata(prompt_token_count=100, candidates_token_count=20),
    )


class FakeClient:
    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []
        self.models = NS(generate_content=self._generate)

    def _generate(self, model, contents, config):
        self.requests.append(list(contents))
        r = self.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


@pytest.fixture
def conn():
    return db.connect(":memory:")


def make_agent(conn, responses):
    client = FakeClient(responses)
    return SupportAgent(conn, "C001", client=client, trace=False), client


def test_plain_reply(conn):
    agent, _ = make_agent(conn, [response(text("Hello!"))])
    reply = agent.chat("hi")
    assert reply.text == "Hello!" and reply.actions == [] and reply.model_calls == 1


def test_thought_parts_are_not_shown_to_customer(conn):
    agent, _ = make_agent(conn, [response(types.Part(text="internal reasoning", thought=True), text("Hello!"))])
    assert agent.chat("hi").text == "Hello!"


def test_tool_call_then_reply(conn):
    agent, client = make_agent(conn, [
        response(call("cancel_order", {"order_id": "ORD-1001", "reason": "mistake"})),
        response(text("Done, ORD-1001 is cancelled.")),
    ])
    reply = agent.chat("yes, cancel it")
    assert reply.text == "Done, ORD-1001 is cancelled."
    assert reply.actions[0]["tool"] == "cancel_order" and not reply.actions[0]["is_error"]
    assert conn.execute("SELECT status FROM orders WHERE id='ORD-1001'").fetchone()[0] == "cancelled"
    # The second request must carry the function response, matched by id and name.
    fr = client.requests[1][-1].parts[0].function_response
    assert fr.id == "fc_1" and fr.name == "cancel_order" and fr.response["output"]["ok"] is True


def test_policy_violation_is_returned_to_model_as_error(conn):
    agent, client = make_agent(conn, [
        response(call("cancel_order", {"order_id": "ORD-1002", "reason": "x"})),
        response(text("Sorry, it has shipped.")),
    ])
    agent.chat("cancel ORD-1002")
    fr = client.requests[1][-1].parts[0].function_response
    assert fr.response["error"]["error"] == "policy_violation"


def test_parallel_calls_return_in_one_turn(conn):
    agent, client = make_agent(conn, [
        response(call("get_order", {"order_id": "ORD-1001"}, "a"), call("get_order", {"order_id": "ORD-1002"}, "b")),
        response(text("Here you go.")),
    ])
    agent.chat("status of both?")
    last = client.requests[1][-1]
    assert last.role == "user" and [p.function_response.id for p in last.parts] == ["a", "b"]


def test_step_limit_escalates(conn, monkeypatch):
    monkeypatch.setattr(config, "MAX_AGENT_STEPS", 3)
    agent, _ = make_agent(conn, [response(call("list_orders", {}, f"t{i}")) for i in range(3)])
    reply = agent.chat("loop forever")
    assert reply.text == FALLBACK_REPLY
    assert conn.execute("SELECT COUNT(*) FROM tickets").fetchone()[0] == 1
    assert agent.history[-1].role == "model"  # conversation left in a valid state


def test_safety_block_escalates(conn):
    agent, _ = make_agent(conn, [response(finish="SAFETY")])
    assert agent.chat("...").text == FALLBACK_REPLY
    assert conn.execute("SELECT COUNT(*) FROM tickets").fetchone()[0] == 1


def test_malformed_call_is_retried(conn):
    agent, _ = make_agent(conn, [response(finish="MALFORMED_FUNCTION_CALL"), response(text("Recovered."))])
    reply = agent.chat("hi")
    assert reply.text == "Recovered." and reply.model_calls == 2


def test_api_error_rolls_back_turn(conn):
    err = errors.ServerError(503, {"error": {"code": 503, "message": "overloaded", "status": "UNAVAILABLE"}})
    agent, _ = make_agent(conn, [response(text("hi")), err])
    agent.chat("first")
    reply = agent.chat("second")
    assert reply.text == ERROR_REPLY
    assert len(agent.history) == 2  # only the first, successful turn remains
