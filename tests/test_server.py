"""The HTTP layer: who can sign in, and what each login can reach. No API key needed."""

import pytest
from fastapi.testclient import TestClient

from app import auth, config
from app.server import create_app

from .test_agent_loop import FakeClient, call, response, text

REFUND = {"order_id": "ORD-1004", "amount": 18999, "claim": "damaged_or_faulty", "reason": "faulty"}


@pytest.fixture
def model():
    return FakeClient([])


@pytest.fixture
def app(model):
    auth._failures.clear()
    return create_app(":memory:", client=model)


def sign_in(app, role=None, email=None):
    client = TestClient(app)
    if role:
        body = {"email": email or "supervisor@example.com", "password": config.DEMO_PASSWORD}
        assert client.post(f"/api/login/{role}", json=body).status_code == 200
    return client


@pytest.fixture
def priya(app):
    return sign_in(app, "customer", "priya@example.com")


@pytest.fixture
def staff(app):
    return sign_in(app, "staff")


STAFF_ROUTES = [("GET", "/api/ops/state"), ("POST", "/api/ops/approvals/1/approve"), ("POST", "/api/ops/tickets/1/resolve"),
                ("POST", "/api/ops/reset"), ("POST", "/api/ops/approvals/1/evidence/item-received"), ("GET", "/api/ops/photos/1"),
                ("GET", "/api/ops/conversations/x")]
CUSTOMER_ROUTES = [("GET", "/api/me"), ("POST", "/api/conversations"), ("POST", "/api/chat"), ("POST", "/api/claims/1/photos")]


@pytest.mark.parametrize("method,path", STAFF_ROUTES + CUSTOMER_ROUTES)
def test_nothing_works_without_signing_in(app, method, path):
    json = {"note": "x", "conversation_id": "x", "message": "x"} if method == "POST" else None
    assert sign_in(app).request(method, path, json=json).status_code == 401


@pytest.mark.parametrize("method,path", STAFF_ROUTES)
def test_customers_cannot_reach_staff_routes(priya, method, path):
    assert priya.request(method, path, json={"note": "x"} if method == "POST" else None).status_code == 401


def test_a_customer_token_is_not_a_staff_token(app, priya):
    other = TestClient(app, cookies={"staff_session": priya.cookies["customer_session"]})
    assert other.get("/api/ops/state").status_code == 401


def test_every_api_route_needs_a_login_unless_listed_here(app):
    """A new route that forgets its login check fails this test."""
    public = {"/api/info", "/api/login/{role}", "/api/logout/{role}"}
    tested = {"/api/me", "/api/conversations", "/api/chat", "/api/claims/{claim_id}/photos", "/api/ops/state",
              "/api/ops/photos/{photo_id}", "/api/ops/conversations/{conversation_id}", "/api/ops/approvals/{approval_id}/evidence/{step}", "/api/ops/approvals/{approval_id}/{decision}",
                                                "/api/ops/tickets/{ticket_id}/resolve", "/api/ops/reset"}
    assert {p for p in app.openapi()["paths"] if p.startswith("/api/")} == public | tested


def test_customer_sees_only_their_orders(priya):
    me = priya.get("/api/me").json()
    assert me["name"] == "Priya Sharma" and {o["customer_id"] for o in me["orders"]} == {"C001"}


def test_customer_cannot_use_someone_elses_conversation(app, priya):
    convo = priya.post("/api/conversations").json()["conversation_id"]
    rahul = sign_in(app, "customer", "rahul@example.com")
    assert rahul.post("/api/chat", json={"conversation_id": convo, "message": "hi"}).status_code == 404


def test_refund_from_chat_to_approval(priya, staff, model):
    model.responses = [response(call("request_refund", REFUND)), response(text("Send ₹18,999 for approval?")),
                       response(call("request_refund", REFUND)), response(text("Sent."))]
    convo = priya.post("/api/conversations").json()["conversation_id"]
    for message in ("refund my phone", "yes"):
        assert priya.post("/api/chat", json={"conversation_id": convo, "message": message}).status_code == 200
    request = staff.get("/api/ops/state").json()["approvals"][0]
    assert request["amount"] == 18999 and request["customer_name"] == "Priya Sharma"
    assert staff.post(f"/api/ops/approvals/{request['id']}/approve").status_code == 409  # the phone isn't back yet
    assert staff.post(f"/api/ops/approvals/{request['id']}/evidence/item-received").status_code == 200
    assert staff.post(f"/api/ops/approvals/{request['id']}/approve").status_code == 200
    assert staff.post(f"/api/ops/approvals/{request['id']}/approve").status_code == 409
    state = staff.get("/api/ops/state").json()
    assert state["stats"]["refunded"] == 18999
    assert state["audit_log"][0]["actor"] == "staff:S001"


def test_long_audit_entries_reach_the_console_whole(priya, staff, model):
    model.responses = [response(call("list_orders", {})), response(text("Here they are."))]  # used to be cut to 500 characters
    convo = priya.post("/api/conversations").json()["conversation_id"]
    priya.post("/api/chat", json={"conversation_id": convo, "message": "where is my order?"})
    entry = staff.get("/api/ops/state").json()["audit_log"][0]
    assert entry["conversation_id"] == convo and len(entry["detail"]["orders"]) == 5


def test_wrong_passwords_are_refused_then_slowed_down(app):
    client = sign_in(app)
    body = {"email": "supervisor@example.com", "password": "guess"}
    assert [client.post("/api/login/staff", json=body).status_code for _ in range(6)] == [401] * 5 + [429]


def test_logout_ends_the_session_on_the_server(app, priya):
    token = priya.cookies["customer_session"]
    priya.post("/api/logout/customer")
    assert TestClient(app, cookies={"customer_session": token}).get("/api/me").status_code == 401


def test_other_websites_cannot_act_through_a_signed_in_browser(staff):
    assert staff.post("/api/ops/reset", headers={"Origin": "https://evil.example"}).status_code == 403


def test_session_cookie_is_hidden_from_scripts(app):
    body = {"email": "priya@example.com", "password": config.DEMO_PASSWORD}
    cookie = TestClient(app).post("/api/login/customer", json=body).headers["set-cookie"].lower()
    assert "httponly" in cookie and "samesite=strict" in cookie


def test_reset_keeps_the_audit_log(app, staff):
    assert staff.post("/api/ops/reset").status_code == 200
    actions = [r[0] for r in app.state.conn.execute("SELECT action FROM audit_log ORDER BY id")]
    assert actions == ["staff_login", "demo_reset"]


def test_reset_and_sample_logins_are_demo_only(app, staff, monkeypatch):
    monkeypatch.setattr(config, "DEMO_MODE", False)
    assert staff.post("/api/ops/reset").status_code == 403
    assert staff.get("/api/info").json()["demo"] is None
    body = {"email": "supervisor@example.com", "password": config.DEMO_PASSWORD}
    assert TestClient(create_app(":memory:")).post("/api/login/staff", json=body).status_code == 401


def test_overlong_message_is_refused_not_cut(priya):
    convo = priya.post("/api/conversations").json()["conversation_id"]
    assert priya.post("/api/chat", json={"conversation_id": convo, "message": "x" * 2001}).status_code == 422


PNG = b"\x89PNG\r\n\x1a\npixels"


@pytest.fixture
def claim(priya, model):
    """Priya asks for a refund that needs a photo. Returns (request id, conversation id)."""
    args = {"order_id": "ORD-1003", "amount": 3200, "claim": "damaged_or_faulty", "reason": "broken"}
    model.responses = [response(call("request_refund", args)), response(text("OK?")), response(call("request_refund", args)), response(text("Sent."))]
    convo = priya.post("/api/conversations").json()["conversation_id"]
    for message in ("my plates broke", "yes"):
        priya.post("/api/chat", json={"conversation_id": convo, "message": message})
    return next(c["id"] for c in priya.get("/api/me").json()["claims"]), convo


def test_photo_from_customer_to_staff(app, priya, staff, claim):
    request_id, convo = claim
    assert staff.post(f"/api/ops/approvals/{request_id}/approve").status_code == 409  # no photo yet
    assert priya.post(f"/api/claims/{request_id}/photos", content=PNG).status_code == 200
    request = staff.get("/api/ops/state").json()["approvals"][0]
    photo = staff.get(f"/api/ops/photos/{request['photos'][0]}")
    assert photo.content == PNG and photo.headers["content-type"] == "image/png" and photo.headers["x-content-type-options"] == "nosniff"
    assert priya.get(f"/api/ops/photos/{request['photos'][0]}").status_code == 401
    chat = staff.get(f"/api/ops/conversations/{request['conversation_id']}").json()["messages"]
    assert request["conversation_id"] == convo and chat[0]["text"] == "my plates broke"
    assert staff.post(f"/api/ops/approvals/{request_id}/approve").status_code == 200
    assert priya.get("/api/me").json()["claims"][0]["status"] == "approved"


def test_photo_upload_is_limited_to_the_owner_and_to_images(app, priya, claim):
    path = f"/api/claims/{claim[0]}/photos"
    assert sign_in(app, "customer", "rahul@example.com").post(path, content=PNG).status_code == 409
    assert priya.post(path, content=b"<script>").status_code == 409
    assert priya.post(path, content=PNG + bytes(5_000_000)).status_code == 413


def test_reset_removes_photos_and_chats(app, staff, claim):
    assert staff.post("/api/ops/reset").status_code == 200
    assert app.state.conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0] == 0
