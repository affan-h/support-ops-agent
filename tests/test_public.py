"""The public demo: visitors are kept apart, keys stay private, and recordings run on the real tools."""

import json
import logging

import anthropic
import httpx2 as httpx
import pytest
from fastapi.testclient import TestClient

from app import config, db, providers, public
from app.agent import SupportAgent

KEY = "sk-visitor-secret-123"


@pytest.fixture
def demo():
    return public.PublicDemo()


@pytest.fixture
def good_key(monkeypatch):
    """Every key is accepted, and the model says hello."""
    def api(request):
        if request.method == "GET":
            return httpx.Response(200, json={"data": []})
        return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": "Hello!"}, "finish_reason": "stop"}]})
    real = providers.connect
    monkeypatch.setattr(providers, "connect", lambda p, k, m: real(p, k, m, transport=httpx.MockTransport(api)))


def login(client, role="customer", email="priya@example.com"):
    email = "supervisor@example.com" if role == "staff" else email
    assert client.post(f"/api/login/{role}", json={"email": email, "password": config.DEMO_PASSWORD}).status_code == 200


# --- visitors ------------------------------------------------------------------------------
def test_visitors_cannot_see_each_other(demo):
    a, b = TestClient(demo), TestClient(demo)
    convo = a.post("/api/recordings/phone").json()["conversation_id"]
    login(a), login(a, "staff"), login(b, "staff")
    a.post("/api/chat", json={"conversation_id": convo, "message": public.RECORDINGS["phone"]["turns"][0]["customer"]})
    assert len(a.get(f"/api/ops/conversations/{convo}").json()["messages"]) == 2
    assert b.get(f"/api/ops/conversations/{convo}").json()["messages"] == []
    stolen = TestClient(demo, cookies={"staff_session": a.cookies["staff_session"]})
    assert stolen.get("/api/ops/state").status_code == 401


def test_opening_the_page_costs_no_memory(demo):
    client = TestClient(demo)
    assert client.get("/").status_code == 200 and client.get("/healthz").json() == {"ok": True}
    assert demo.visitors == {}


def test_a_full_demo_turns_newcomers_away_but_reuses_idle_copies(demo, monkeypatch):
    monkeypatch.setattr(public, "MAX_VISITORS", 1)
    first = TestClient(demo)
    first.get("/api/info")
    assert TestClient(demo).get("/api/info").status_code == 503 and first.get("/api/info").status_code == 200
    next(iter(demo.visitors.values())).last_used -= public.BUSY_S + 1
    assert TestClient(demo).get("/api/info").status_code == 200 and len(demo.visitors) == 1


def test_oversized_requests_are_refused_before_they_are_read(demo):
    assert TestClient(demo).post("/api/ai/connect", content=b"x" * (public.MAX_BODY + 1)).status_code == 413


def test_each_store_has_a_size_limit(demo):
    client = TestClient(demo)
    client.get("/api/info")
    conn = next(iter(demo.visitors.values())).app.state.conn
    with pytest.raises(Exception, match="full"):
        conn.execute("CREATE TABLE big AS SELECT randomblob(?) AS x", (public.MAX_STORE_PAGES * 4096,))


def test_other_websites_cannot_connect_or_disconnect(demo):
    assert TestClient(demo).post("/api/ai/disconnect", headers={"Origin": "https://evil.example"}).status_code == 403


# --- keys ----------------------------------------------------------------------------------
def test_without_an_ai_the_owners_is_never_used(demo, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "owner")
    monkeypatch.setattr("app.agent.make_client", lambda *a: pytest.fail("used the server's own model access"))
    client = TestClient(demo)
    login(client)
    assert client.post("/api/conversations").status_code == 503


@pytest.mark.parametrize("provider", ["claude", "gemini", "openrouter"])
def test_key_is_never_returned_logged_or_stored(demo, good_key, caplog, tmp_path, provider):
    caplog.set_level(logging.DEBUG)
    client = TestClient(demo)
    login(client), login(client, "staff")
    answers = [client.post("/api/ai/connect", json={"provider": provider, "key": KEY})]
    assert answers[0].json()["connected"]
    answers += [client.get("/api/ai"), client.get("/api/info"), client.get("/api/ops/state"), client.post("/api/conversations")]
    assert all(a.status_code == 200 and KEY not in a.text for a in answers)
    dump = "\n".join(next(iter(demo.visitors.values())).app.state.conn.iterdump())
    assert KEY not in dump and KEY not in caplog.text
    assert not list(tmp_path.rglob("*.jsonl"))  # no traces of visitors' chats either


def test_chat_with_a_connected_ai_then_disconnect(demo, good_key):
    client = TestClient(demo)
    login(client)
    client.post("/api/ai/connect", json={"provider": "gemini", "key": KEY})
    chat = {"conversation_id": client.post("/api/conversations").json()["conversation_id"], "message": "hi"}
    assert client.post("/api/chat", json=chat).json()["reply"] == "Hello!"
    client.post("/api/ai/disconnect")
    assert client.post("/api/chat", json=chat).status_code == 404
    assert next(iter(demo.visitors.values())).client is None


@pytest.mark.parametrize("status", [400, 401, 403])
def test_a_refused_key_is_explained_and_not_kept(demo, monkeypatch, status):
    refuse = httpx.MockTransport(lambda r: httpx.Response(status, json={"error": {"message": f"bad key {KEY}"}}))
    real = providers.connect
    monkeypatch.setattr(providers, "connect", lambda p, k, m: real(p, k, m, transport=refuse))
    client = TestClient(demo)
    for provider in ("claude", "gemini", "openrouter"):
        r = client.post("/api/ai/connect", json={"provider": provider, "key": KEY})
        assert r.status_code == 400 and "refused this key" in r.json()["detail"] and KEY not in r.text
    assert not client.get("/api/ai").json()["connected"]


def test_visitors_choose_a_provider_never_an_address():
    with pytest.raises(ValueError):
        providers.connect("openrouter", KEY, "x y\nz")
    with pytest.raises(ValueError):
        providers.connect("claude", KEY, "claude-haiku-4-5")


# --- recordings ----------------------------------------------------------------------------
@pytest.mark.parametrize("recording_id", public.RECORDINGS)
def test_recordings_still_match_what_the_tools_do(demo, recording_id):
    """The replies are recorded but the tools run live, so a rule change must not leave them saying something untrue."""
    client = TestClient(demo)
    for _ in range(2):  # a second play starts from fresh data and gives the same numbers
        started = client.post(f"/api/recordings/{recording_id}").json()
        login(client, email=started["email"])
        for turn in public.RECORDINGS[recording_id]["turns"]:
            r = client.post("/api/chat", json={"conversation_id": started["conversation_id"], "message": turn["customer"]}).json()
            assert r["reply"] == turn["agent"] and r["problem"] is None
            assert [a["result"] for a in r["actions"]] == [a["result"] for a in turn["actions"]]


def test_a_recording_does_not_answer_other_messages(demo):
    client = TestClient(demo)
    started = client.post("/api/recordings/phone").json()
    login(client, email=started["email"])
    r = client.post("/api/chat", json={"conversation_id": started["conversation_id"], "message": "something else"}).json()
    assert r["reply"] == "Sorry, I'm having trouble right now. Please try again in a moment." and r["actions"] == []


# --- other models --------------------------------------------------------------------------
def openai_style(*answers):
    sent, answers = [], list(answers)

    def api(request):
        sent.append(json.loads(request.content))
        status, body = answers.pop(0)
        return httpx.Response(status, json=body)
    return providers.OpenAIStyleClient("https://model.example/v1", KEY, httpx.MockTransport(api)), sent


def message(finish, **m):
    return 200, {"choices": [{"message": {"role": "assistant", **m}, "finish_reason": finish}], "usage": {"prompt_tokens": 7, "completion_tokens": 3}}


def test_openai_style_models_run_the_same_loop():
    call = {"id": "c1", "type": "function", "function": {"name": "get_order", "arguments": '{"order_id": "ORD-1002"}'},
            "extra_content": {"google": {"thought_signature": "sig"}}}
    client, sent = openai_style(message("tool_calls", content=None, tool_calls=[call]), message("stop", content="It has shipped."),
                                message("stop", content="Bye."))
    agent = SupportAgent(db.connect(":memory:"), "C001", client=client, model="some/model", trace=False)
    reply = agent.chat("where is it?")
    assert reply.text == "It has shipped." and reply.actions[0]["result"]["status"] == "shipped" and reply.input_tokens == 14
    agent.chat("thanks")
    system, user, step, result, answer, thanks = sent[2]["messages"]
    assert sent[2]["model"] == "some/model" and len(sent[2]["tools"]) == 7 and system["role"] == "system"
    assert step["tool_calls"] == [call]  # including the signature Gemini insists on
    assert result["role"] == "tool" and result["tool_call_id"] == "c1" and answer["content"] == "It has shipped."


@pytest.mark.parametrize("bad", ['{"order_id": ', "[1]"])
def test_broken_tool_arguments_are_tried_again(bad):
    call = {"id": "c1", "type": "function", "function": {"name": "get_order", "arguments": bad}}
    client, _ = openai_style(message("tool_calls", tool_calls=[call]), message("stop", content="Hi."))
    reply = SupportAgent(db.connect(":memory:"), "C001", client=client, trace=False).chat("hi")
    assert reply.text == "Hi." and reply.actions == []


def test_cut_off_tool_call_does_not_run():
    call = {"id": "c1", "type": "function", "function": {"name": "list_orders", "arguments": "{}"}}
    client, _ = openai_style(message("length", tool_calls=[call]))
    reply = SupportAgent(db.connect(":memory:"), "C001", client=client, trace=False).chat("hi")
    assert "ticket #1" in reply.text and reply.actions == []


def test_busy_provider_is_retried_then_explained(monkeypatch):
    monkeypatch.setattr(providers.time, "sleep", lambda s: None)
    busy = (429, {"error": {"message": "slow down"}})
    client, sent = openai_style(busy, message("stop", content="Hi."))
    agent = SupportAgent(db.connect(":memory:"), "C001", client=client, trace=False)
    assert agent.chat("hi").text == "Hi." and len(sent) == 2
    client, sent = openai_style(busy, busy, (200, {"error": {"code": 429, "message": "upstream"}}))
    agent = SupportAgent(db.connect(":memory:"), "C001", client=client, trace=False)
    assert agent.chat("hi").failure == "api" and "free quota" in providers.explain(agent.last_exception)


def test_errors_are_explained_without_details_of_the_server():
    assert "no credit" in providers.explain(providers.ProviderError(402))
    assert providers.explain(FileNotFoundError("/secret/path")) == "The AI provider isn't answering. Try again in a moment."
    assert issubclass(anthropic.AuthenticationError, anthropic.APIStatusError)  # so it carries the status explain() reads
