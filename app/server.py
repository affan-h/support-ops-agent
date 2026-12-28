"""HTTP API and web page: customer chat on one side, staff console on the other.

    uvicorn app.server:app     ->  http://127.0.0.1:8000

Each side has its own login. Every customer route takes the customer from the session cookie,
and every /api/ops route requires a staff session.
"""

import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Literal
from urllib.parse import urlsplit

from fastapi import Cookie, Depends, FastAPI, HTTPException, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from . import auth, config, db
from .agent import SupportAgent
from .policy import MAX_PHOTO_BYTES
from .tools import ToolError, decide_approval, record_return, require_return, resolve_ticket, submit_photo

IDLE_S = 3600  # conversations unused for this long are dropped from memory
Role = Literal["customer", "staff"]


class LoginIn(BaseModel):
    email: str = Field(max_length=200)
    password: str = Field(max_length=200)


class ChatIn(BaseModel):
    conversation_id: str
    message: str = Field(max_length=2000)


class ResolveIn(BaseModel):
    note: str = Field(min_length=1, max_length=1000)


@dataclass
class Conversation:
    agent: SupportAgent
    customer_id: str
    lock: threading.Lock = field(default_factory=threading.Lock)  # one turn at a time
    last_used: float = field(default_factory=time.time)


def create_app(db_path: str | None = None, client=None) -> FastAPI:
    app = FastAPI(title="Resolve")
    conn = app.state.conn = db.connect(db_path or config.DB_PATH)
    # Chat history lives in this process, so run one worker. The money rules don't depend on
    # that: they hold in the database, across processes.
    conversations: dict[str, Conversation] = {}
    if config.DEMO_MODE:
        auth.seed_demo_logins(conn)

    @app.middleware("http")
    async def same_origin(request: Request, call_next):
        """Another website must not be able to make a signed-in browser approve a refund."""
        origin = request.headers.get("origin")
        if request.method not in ("GET", "HEAD") and origin and urlsplit(origin).netloc != request.headers.get("host"):
            return JSONResponse({"detail": "Cross-site request refused."}, 403)
        response = await call_next(request)
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    def customer(customer_session: Annotated[str | None, Cookie()] = None) -> str:
        cid = auth.subject(conn, "customer", customer_session)
        if cid is None:
            raise HTTPException(401, "Please sign in.")
        return cid

    def staff(staff_session: Annotated[str | None, Cookie()] = None) -> str:
        sid = auth.subject(conn, "staff", staff_session)
        if sid is None:
            raise HTTPException(401, "Staff sign-in required.")
        return sid

    CustomerId, StaffId = Annotated[str, Depends(customer)], Annotated[str, Depends(staff)]

    @app.get("/")
    def index():
        return FileResponse(Path(__file__).parent / "static" / "index.html")

    @app.get("/api/info")
    def info():
        demo = {"customers": [{"name": c[1], "email": c[2]} for c in db.CUSTOMERS], "staff": db.STAFF[0][2],
                "password": config.DEMO_PASSWORD} if config.DEMO_MODE else None
        return {"store": config.STORE_NAME, "today": config.TODAY.isoformat(), "model": config.MODEL, "demo": demo}

    # --- signing in ---------------------------------------------------------
    @app.post("/api/login/{role}")
    def login(role: Role, body: LoginIn, response: Response):
        try:
            token = auth.login(conn, role, body.email, body.password)
        except auth.TooManyAttempts:
            raise HTTPException(429, "Too many attempts. Wait a minute and try again.")
        if token is None:
            raise HTTPException(401, "Wrong email or password.")
        response.set_cookie(f"{role}_session", token, max_age=config.SESSION_HOURS * 3600, httponly=True,
                            samesite="strict", secure=config.COOKIE_SECURE)
        return {"ok": True}

    @app.post("/api/logout/{role}")
    def logout(role: Role, request: Request, response: Response):
        auth.logout(conn, request.cookies.get(f"{role}_session"))
        response.delete_cookie(f"{role}_session")
        return {"ok": True}

    # --- customer -----------------------------------------------------------
    @app.get("/api/me")
    def me(cid: CustomerId):
        with conn.lock:
            name = conn.execute("SELECT name FROM customers WHERE id = ?", (cid,)).fetchone()["name"]
        return {"name": name, "orders": db.customer_orders(conn, cid), "claims": db.customer_claims(conn, cid)}

    @app.post("/api/conversations")
    def start(cid: CustomerId):
        try:
            agent = SupportAgent(conn, cid, client=client)
        except ValueError as e:  # the Gemini client has no API key
            raise HTTPException(503, f"The agent isn't configured: {e}")
        now = time.time()
        for key in [k for k, c in list(conversations.items()) if now - c.last_used > IDLE_S]:
            conversations.pop(key, None)
        conversations[agent.ctx.conversation_id] = Conversation(agent, cid)
        return {"conversation_id": agent.ctx.conversation_id}

    @app.post("/api/chat")
    def chat(body: ChatIn, cid: CustomerId):
        convo = conversations.get(body.conversation_id)
        if convo is None or convo.customer_id != cid:
            raise HTTPException(404, "Conversation not found; start a new one.")
        if not body.message.strip():
            raise HTTPException(400, "Message is empty.")
        with convo.lock:
            convo.last_used = time.time()
            reply = convo.agent.chat(body.message)
        return {"reply": reply.text, "actions": reply.actions}

    @app.post("/api/claims/{claim_id}/photos")
    async def add_photo(claim_id: int, request: Request, cid: CustomerId):
        """The body is the image itself. Reading stops as soon as it is too large."""
        data = bytearray()
        async for chunk in request.stream():
            data += chunk
            if len(data) > MAX_PHOTO_BYTES:
                raise HTTPException(413, f"The photo is larger than {MAX_PHOTO_BYTES // 1_000_000} MB.")
        try:
            return await run_in_threadpool(submit_photo, conn, claim_id, cid, bytes(data))
        except ToolError as e:
            raise HTTPException(409, str(e))

    # --- staff --------------------------------------------------------------
    @app.get("/api/ops/state")
    def ops_state(sid: StaffId):
        return db.ops_snapshot(conn)

    @app.post("/api/ops/approvals/{approval_id}/{decision}")
    def decide(approval_id: int, decision: Literal["approve", "reject"], sid: StaffId):
        try:
            return decide_approval(conn, approval_id, decision == "approve", sid, config.TODAY)
        except ToolError as e:
            raise HTTPException(409, str(e))

    @app.post("/api/ops/approvals/{approval_id}/evidence/{step}")
    def evidence(approval_id: int, step: Literal["require-return", "item-received"], sid: StaffId):
        try:
            if step == "require-return":
                return require_return(conn, approval_id, sid)
            return record_return(conn, approval_id, sid, config.TODAY)
        except ToolError as e:
            raise HTTPException(409, str(e))

    @app.get("/api/ops/photos/{photo_id}")
    def photo(photo_id: int, sid: StaffId):
        with conn.lock:
            row = conn.execute("SELECT media_type, data FROM photos WHERE id = ?", (photo_id,)).fetchone()
        if row is None:
            raise HTTPException(404, "No such photo.")
        return Response(row["data"], media_type=row["media_type"], headers={"Cache-Control": "private, no-store"})

    @app.get("/api/ops/conversations/{conversation_id}")
    def transcript(conversation_id: str, sid: StaffId):
        return {"messages": db.conversation(conn, conversation_id)}

    @app.post("/api/ops/tickets/{ticket_id}/resolve")
    def resolve(ticket_id: int, body: ResolveIn, sid: StaffId):
        try:
            return resolve_ticket(conn, ticket_id, body.note, sid)
        except ToolError as e:
            raise HTTPException(409, str(e))

    @app.post("/api/ops/reset")
    def reset(sid: StaffId):
        if not config.DEMO_MODE:
            raise HTTPException(403, "Only available in demo mode.")
        conversations.clear()
        db.reset(conn, f"staff:{sid}")
        return {"ok": True}

    return app


def __getattr__(name: str):
    """Build `app` when uvicorn asks for it, so importing this module opens no database."""
    if name == "app":
        globals()["app"] = create_app()
        return globals()["app"]
    raise AttributeError(name)
