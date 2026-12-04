"""HTTP API and web console: customer chat, live operations view, supervisor approvals.

    uvicorn app.server:app --reload     ->  http://127.0.0.1:8000
"""

import threading
import uuid
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from . import config, db
from .agent import SupportAgent
from .tools import ToolError, decide_approval

app = FastAPI(title="Resolve")
conn = db.connect(config.DB_PATH)
lock = threading.Lock()  # one SQLite connection, so serialize writes (fine for a demo)
sessions: dict[str, SupportAgent] = {}


class StartSession(BaseModel):
    customer_id: str


class ChatIn(BaseModel):
    session_id: str
    message: str


@app.get("/")
def index():
    return FileResponse(Path(__file__).parent / "static" / "index.html")


@app.get("/api/customers")
def customers():
    return [dict(r) for r in conn.execute("SELECT id, name FROM customers")]


@app.post("/api/session")
def start_session(body: StartSession):
    try:
        agent = SupportAgent(conn, body.customer_id)
    except ValueError as e:
        raise HTTPException(404, str(e))
    sid = uuid.uuid4().hex
    sessions[sid] = agent
    return {"session_id": sid}


@app.get("/api/info")
def info():
    return {"store": config.STORE_NAME, "today": config.TODAY.isoformat(), "model": config.MODEL}


@app.post("/api/chat")
def chat(body: ChatIn):
    agent = sessions.get(body.session_id)
    if agent is None:
        raise HTTPException(404, "Session not found; start a new one.")
    with lock:
        reply = agent.chat(body.message)
    return {
        "reply": reply.text,
        "actions": reply.actions,
        "stats": {
            "model_calls": reply.model_calls,
            "latency_s": reply.latency_s,
            "input_tokens": reply.input_tokens,
            "output_tokens": reply.output_tokens,
        },
    }


@app.get("/api/state")
def state(customer_id: str | None = None):
    return db.snapshot(conn, customer_id)


@app.post("/api/approvals/{approval_id}/{decision}")
def decide(approval_id: int, decision: str):
    if decision not in ("approve", "reject"):
        raise HTTPException(400, "decision must be approve or reject")
    with lock:
        try:
            return decide_approval(conn, approval_id, decision == "approve")
        except ToolError as e:
            raise HTTPException(409, str(e))


@app.post("/api/reset")
def reset():
    with lock:
        db.reset(conn)
        sessions.clear()
    return {"ok": True}
