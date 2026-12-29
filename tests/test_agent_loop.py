"""Tests for the agent loop using a fake Claude client. No API key needed.

The fake client returns scripted responses built from the real SDK types,
so we can check the loop's mechanics (running tools, feeding results back,
step limits, refusals, API errors) quickly and deterministically.
"""

import json
from types import SimpleNamespace as NS

import anthropic
import httpx2 as httpx  # what the Anthropic SDK uses
import pytest
from anthropic.types import Message, TextBlock, ThinkingBlock, ToolUseBlock, Usage

from app import config, db
from app.agent import ERROR_REPLY, SupportAgent, make_client


def text(t):
    return TextBlock(type="text", text=t)


def call(name, args, id="toolu_1"):
    return ToolUseBlock(type="tool_use", id=id, name=name, input=args)


def response(*blocks, stop=None):
    stop = stop or ("tool_use" if any(b.type == "tool_use" for b in blocks) else "end_turn")
    return Message(id="msg_1", type="message", role="assistant", model="fake", content=list(blocks), stop_reason=stop,
                   usage=Usage(input_tokens=30, cache_read_input_tokens=70, output_tokens=20))


def api_error(status):
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    return anthropic.APIStatusError("overloaded", response=httpx.Response(status, request=request), body=None)


class FakeClient:
    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []
        self.messages = NS(create=self._create)

    def _create(self, *, messages, **kwargs):
        self.requests.append(list(messages))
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


def test_thinking_is_not_shown_to_customer(conn):
    agent, _ = make_agent(conn, [response(ThinkingBlock(type="thinking", thinking="internal reasoning", signature="s"), text("Hello!"))])
    assert agent.chat("hi").text == "Hello!"


def test_tool_call_then_reply(conn):
    agent, client = make_agent(conn, [
        response(call("cancel_order", {"order_id": "ORD-1001", "reason": "mistake"})),
        response(text("Cancel ORD-1001 and refund ₹2,499?")),
        response(call("cancel_order", {"order_id": "ORD-1001", "reason": "mistake"})),
        response(text("Done, ORD-1001 is cancelled.")),
    ])
    assert agent.chat("cancel ORD-1001").actions[0]["result"]["status"] == "needs_confirmation"
    reply = agent.chat("yes, cancel it")
    assert reply.text == "Done, ORD-1001 is cancelled."
    assert reply.actions[0]["tool"] == "cancel_order" and not reply.actions[0]["is_error"]
    assert conn.execute("SELECT status FROM orders WHERE id='ORD-1001'").fetchone()[0] == "cancelled"
    # The last request must carry the tool result, matched by id.
    result = client.requests[3][-1]["content"][0]
    assert result["tool_use_id"] == "toolu_1" and not result["is_error"] and json.loads(result["content"])["ok"] is True


def test_policy_violation_is_returned_to_model_as_error(conn):
    agent, client = make_agent(conn, [
        response(call("cancel_order", {"order_id": "ORD-1002", "reason": "x"})),
        response(text("Sorry, it has shipped.")),
    ])
    agent.chat("cancel ORD-1002")
    result = client.requests[1][-1]["content"][0]
    assert result["is_error"] and json.loads(result["content"])["error"] == "policy_violation"


def test_parallel_calls_return_in_one_turn(conn):
    agent, client = make_agent(conn, [
        response(call("get_order", {"order_id": "ORD-1001"}, "a"), call("get_order", {"order_id": "ORD-1002"}, "b")),
        response(text("Here you go.")),
    ])
    agent.chat("status of both?")
    last = client.requests[1][-1]
    assert last["role"] == "user" and [b["tool_use_id"] for b in last["content"]] == ["a", "b"]


def test_step_limit_escalates(conn, monkeypatch):
    monkeypatch.setattr(config, "MAX_AGENT_STEPS", 3)
    agent, _ = make_agent(conn, [response(call("list_orders", {}, f"t{i}")) for i in range(3)])
    reply = agent.chat("loop forever")
    assert "ticket #1" in reply.text
    assert conn.execute("SELECT COUNT(*) FROM tickets").fetchone()[0] == 1
    assert agent.history[-1]["role"] == "assistant"  # conversation left in a valid state


@pytest.mark.parametrize("stop", ["refusal", "max_tokens", "model_context_window_exceeded"])
def test_refused_or_cut_off_response_escalates(conn, stop):
    agent, _ = make_agent(conn, [response(text("Your refund of"), stop=stop)])
    reply = agent.chat("...")
    assert "ticket #1" in reply.text and "Your refund of" not in reply.text
    assert conn.execute("SELECT COUNT(*) FROM tickets").fetchone()[0] == 1


def test_tool_call_that_was_cut_off_does_not_run(conn):
    agent, _ = make_agent(conn, [response(call("request_refund", REFUND), stop="max_tokens")])
    assert [a["tool"] for a in agent.chat("refund").actions] == []


@pytest.mark.parametrize("bad", [response(stop="schema_enforcement_failed"), response()])
def test_bad_generation_is_retried(conn, bad):
    agent, _ = make_agent(conn, [bad, response(text("Recovered."))])
    reply = agent.chat("hi")
    assert reply.text == "Recovered." and reply.model_calls == 2


def test_cached_tokens_count_as_input(conn):
    agent, _ = make_agent(conn, [response(text("Hello!"))])
    reply = agent.chat("hi")
    assert (reply.input_tokens, reply.cached_tokens, reply.output_tokens) == (100, 70, 20)


def test_api_error_rolls_back_turn(conn):
    agent, _ = make_agent(conn, [response(text("hi")), OVERLOADED])
    agent.chat("first")
    reply = agent.chat("second")
    assert reply.text == ERROR_REPLY
    assert len(agent.history) == 2  # only the first, successful turn remains


REFUND = {"order_id": "ORD-1003", "amount": 1000, "claim": "damaged_or_faulty", "reason": "chipped"}
OVERLOADED = api_error(529)


def total_requested(conn):
    return conn.execute("SELECT COALESCE(SUM(amount), 0) FROM approvals WHERE order_id = 'ORD-1003'").fetchone()[0]


@pytest.mark.parametrize("failure", [OVERLOADED, anthropic.APIConnectionError(request=httpx.Request("POST", "https://x")), TimeoutError("timed out")])
def test_failure_after_a_request_does_not_lead_to_a_second_one(conn, failure):
    agent, client = make_agent(conn, [
        response(call("request_refund", REFUND)), response(text("Refund ₹1,000 on ORD-1003?")),
        response(call("request_refund", REFUND)), failure,  # filed, then the API dies
        response(call("request_refund", REFUND)), response(text("It's done already.")),
    ])
    agent.chat("refund ₹1,000")
    reply = agent.chat("yes")
    assert reply.failure == "api" and "₹1,000 refund" in reply.text  # the customer is told
    agent.chat("yes, please")
    assert "₹1,000 refund" in client.requests[-1][5]["content"]  # and the model remembers
    assert total_requested(conn) == 1000


def test_proposal_the_customer_never_saw_cannot_be_confirmed(conn):
    agent, _ = make_agent(conn, [
        response(call("request_refund", REFUND)), OVERLOADED,  # fails before the customer is told the terms
        response(call("request_refund", REFUND)), response(text("Refund ₹1,000?")),
    ])
    agent.chat("refund ₹1,000")
    assert agent.chat("hello?").actions[0]["result"]["status"] == "needs_confirmation"
    assert total_requested(conn) == 0


def test_empty_reply_really_opens_the_ticket_it_mentions(conn):
    agent, _ = make_agent(conn, [response(text(" "))])
    assert "ticket #1" in agent.chat("hi").text
    assert conn.execute("SELECT COUNT(*) FROM tickets").fetchone()[0] == 1


def test_bug_in_our_code_is_not_reported_as_an_api_failure(conn):
    agent, _ = make_agent(conn, [RuntimeError("bug")])
    reply = agent.chat("hi")
    assert reply.failure == "internal" and reply.text == ERROR_REPLY and agent.history == []


def test_chat_is_kept_for_staff_even_when_the_turn_fails(conn):
    agent, _ = make_agent(conn, [response(text("Hello!")), OVERLOADED])
    agent.chat("hi")
    agent.chat("refund please")
    kept = db.conversation(conn, agent.ctx.conversation_id)
    assert [(m["role"], m["text"]) for m in kept] == [
        ("customer", "hi"), ("agent", "Hello!"), ("customer", "refund please"), ("agent", ERROR_REPLY)]


def test_chat_still_works_if_messages_cannot_be_saved(conn):
    conn.execute("DROP TABLE messages")
    agent, _ = make_agent(conn, [response(text("Hello!"))])
    assert agent.chat("hi").text == "Hello!"


# --- through the real SDK, with only the network replaced -----------------------------------
def test_requests_the_sdk_really_sends(conn):
    """Thinking and tool ids must come back exactly as Claude sent them, or the API rejects the next step."""
    thinking = {"type": "thinking", "thinking": "", "signature": "sig=="}
    use = {"type": "tool_use", "id": "toolu_9", "name": "list_orders", "input": {}}
    answers = [([thinking, use], "tool_use"), ([{"type": "text", "text": "You have orders."}], "end_turn")]
    sent = []

    def api(request):
        sent.append(json.loads(request.content))
        content, stop = answers.pop(0)
        return httpx.Response(200, json={"id": "msg_1", "type": "message", "role": "assistant", "model": "m", "content": content,
                                         "stop_reason": stop, "stop_sequence": None, "usage": {"input_tokens": 1, "output_tokens": 1}})

    client = anthropic.Anthropic(api_key="test", http_client=anthropic.DefaultHttpxClient(transport=httpx.MockTransport(api)))
    assert SupportAgent(conn, "C001", client=client, trace=False).chat("my orders?").text == "You have orders."
    first, second = sent
    assert first["model"] == config.MODEL and first["output_config"] == {"effort": config.EFFORT}
    assert len(first["tools"]) == 7 and all(t["input_schema"]["type"] == "object" for t in first["tools"])
    assert (first["system"], first["tools"]) == (second["system"], second["tools"])  # or the cache and thinking are lost
    question, step, results = second["messages"]
    assert [b["type"] for b in step["content"]] == ["thinking", "tool_use"]
    assert step["content"][0]["signature"] == "sig==" and step["content"][1]["id"] == "toolu_9"
    assert results["content"][0]["type"] == "tool_result" and results["content"][0]["tool_use_id"] == "toolu_9"


def test_missing_credentials_are_reported_at_the_start(monkeypatch):
    monkeypatch.setattr(config, "CLAUDE_BACKEND", "api")
    monkeypatch.setattr(anthropic, "Anthropic", lambda **kw: NS(api_key=None, auth_token=None, credentials=None))
    with pytest.raises(ValueError, match="ANTHROPIC_API_KEY"):
        make_client()
