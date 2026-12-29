"""The public demo: one link that anyone can open.

    uvicorn app.public:app     (render.yaml deploys this)

- Every visitor gets a private store in memory: a whole copy of the app that nobody else can reach,
  dropped after an hour without use.
- With no AI connected, visitors can play recorded conversations. The model's steps are recorded;
  the tools, policy, approvals and audit log really run.
- To chat freely they connect their own AI. The key stays in this process's memory, inside that
  visitor's copy. It is never written to disk, logged, or sent back to the browser.
- The owner's credentials are never used: there is no fallback to the server's own model settings.
"""

import json
import secrets
import threading
import time
from dataclasses import dataclass, field
from http.cookies import SimpleCookie
from pathlib import Path
from typing import Literal

import anthropic
from anthropic.types import Message, TextBlock, ToolUseBlock, Usage
from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field, SecretStr
from starlette.datastructures import Headers, MutableHeaders

from . import config, db, providers
from .agent import SupportAgent
from .policy import MAX_PHOTO_BYTES
from .server import Conversation, create_app

MAX_VISITORS = 60  # copies kept at once, to fit a small free server
IDLE_S = 3600
BUSY_S = 300  # when full, a copy unused for this long may be replaced
MAX_STORE_PAGES = 1500  # of 4 KB: about 6 MB for each visitor's store, photos included
MAX_BODY = MAX_PHOTO_BYTES + 100_000
# The page can only talk to this server, and to OpenRouter for its public list of models.
CSP = ("default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; "
       "connect-src 'self' https://openrouter.ai; frame-ancestors 'none'; base-uri 'none'; form-action 'self'")
RECORDINGS = {r["id"]: r for r in json.loads((Path(__file__).parent / "recordings.json").read_text(encoding="utf-8"))}


class RecordedClient:
    """Plays back the model's side of a recorded conversation, one step per call."""

    def __init__(self, recording: dict):
        self.messages = self
        self._steps = []
        for turn in recording["turns"]:
            self._steps += [ToolUseBlock(type="tool_use", id="", name=a["tool"], input=a["input"]) for a in turn["actions"]]
            self._steps.append(TextBlock(type="text", text=turn["agent"]))
        self._said = [t["customer"] for t in recording["turns"]]

    def create(self, *, messages: list[dict], **settings) -> Message:
        said = [m["content"] for m in messages if m["role"] == "user" and isinstance(m["content"], str)]
        if said != self._said[:len(said)] or not self._steps:
            raise providers.ProviderError(400, "not part of the recording")
        block = self._steps.pop(0)
        if block.type == "tool_use":
            block.id = f"toolu_{secrets.token_hex(8)}"
        return Message(
            id="msg_recorded", type="message", role="assistant", model="recorded", content=[block],
            stop_reason="tool_use" if block.type == "tool_use" else "end_turn", usage=Usage(input_tokens=0, output_tokens=0))


class ConnectIn(BaseModel):
    provider: Literal["claude", "gemini", "openrouter"]
    model: str | None = Field(None, max_length=100)
    key: SecretStr | None = Field(None, max_length=500)  # SecretStr: shows as *** if it ever reaches a log
    code: str | None = Field(None, max_length=500)  # OpenRouter sign-in, instead of a key
    verifier: str | None = Field(None, max_length=200)


@dataclass
class Visitor:
    client: object | None = None
    provider: str | None = None
    model: str | None = None
    app: FastAPI = None
    last_used: float = field(default_factory=time.time)

    def __post_init__(self):
        self.app = create_app(":memory:", make_agent=self._make_agent, public=True)
        self.app.state.conn.execute(f"PRAGMA max_page_count = {MAX_STORE_PAGES}")
        self._add_routes()

    def _make_agent(self, conn, customer_id: str) -> SupportAgent:
        if self.client is None:
            raise ValueError("connect an AI first.")
        return SupportAgent(conn, customer_id, client=self.client, model=self.model, trace=False)

    def _status(self) -> dict:
        return {"connected": self.client is not None, "provider": self.provider, "model": self.model}

    def _add_routes(self) -> None:
        """These need no login: they only touch this visitor's own copy."""
        app = self.app

        @app.get("/api/ai")
        def status():
            return self._status() | {"claude_models": providers.CLAUDE_MODELS,
                                     "default_models": {name: p[2] for name, p in providers.OPENAI_STYLE.items()},
                                     "recordings": [{"id": r["id"], "title": r["title"]} for r in RECORDINGS.values()]}

        @app.post("/api/ai/connect")
        def connect(body: ConnectIn):
            try:
                if body.code and body.verifier and body.provider == "openrouter":
                    key = providers.openrouter_key(body.code, body.verifier)
                elif body.key:
                    key = body.key.get_secret_value().strip()
                    if not key.isascii() or not key.isprintable() or not key:
                        raise ValueError("That doesn't look like an API key.")
                else:
                    raise ValueError("Enter an API key.")
                client, model = providers.connect(body.provider, key, body.model)
            except ValueError as e:
                raise HTTPException(400, str(e))
            except (anthropic.APIError, OSError) as e:
                raise HTTPException(400, providers.explain(e, connecting=True))
            self.client, self.provider, self.model = client, body.provider, model
            app.state.conversations.clear()  # they use the previous AI
            return self._status()

        @app.post("/api/ai/disconnect")
        def disconnect():
            self.client = self.provider = self.model = None
            app.state.conversations.clear()  # they hold the key too
            return self._status()

        @app.post("/api/recordings/{recording_id}")
        def play(recording_id: str):
            """Start a recording on fresh data, so its order and request numbers come out the same."""
            recording = RECORDINGS.get(recording_id)
            if recording is None:
                raise HTTPException(404, "No such recording.")
            app.state.conversations.clear()
            db.reset(app.state.conn, "system")
            agent = SupportAgent(app.state.conn, recording["customer_id"], client=RecordedClient(recording), trace=False)
            app.state.conversations[agent.ctx.conversation_id] = Conversation(agent, recording["customer_id"])
            email = next(c[2] for c in db.CUSTOMERS if c[0] == recording["customer_id"])
            return {"conversation_id": agent.ctx.conversation_id, "email": email, "messages": [t["customer"] for t in recording["turns"]]}


class PublicDemo:
    """Sends each visitor's requests to their own copy of the app, found by a random cookie."""

    def __init__(self):
        self.visitors: dict[str, Visitor] = {}
        self._lock = threading.Lock()
        self.front = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

        @self.front.get("/")
        def index():
            return FileResponse(Path(__file__).parent / "static" / "index.html",
                                headers={"Referrer-Policy": "no-referrer", "X-Content-Type-Options": "nosniff", "Content-Security-Policy": CSP})

        @self.front.get("/healthz")
        def health():
            return {"ok": True}

    def _visitor(self, token: str | None) -> tuple[Visitor | None, str | None]:
        """(visitor, new token to set), or (None, None) when the demo is full."""
        with self._lock:
            now = time.time()
            if token in self.visitors:
                self.visitors[token].last_used = now
                return self.visitors[token], None
            for old in [t for t, v in self.visitors.items() if now - v.last_used > IDLE_S]:
                del self.visitors[old]
            if len(self.visitors) >= MAX_VISITORS:
                oldest = min(self.visitors, key=lambda t: self.visitors[t].last_used)
                if now - self.visitors[oldest].last_used < BUSY_S:
                    return None, None
                del self.visitors[oldest]
            token = secrets.token_urlsafe(32)
            self.visitors[token] = Visitor()
            return self.visitors[token], token

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or not scope["path"].startswith("/api/"):
            return await self.front(scope, receive, send)
        headers = Headers(scope=scope)
        length = headers.get("content-length", "")
        if "transfer-encoding" in headers or (length and (not length.isdigit() or int(length) > MAX_BODY)):
            return await JSONResponse({"detail": "The request is too large."}, 413)(scope, receive, send)
        cookie = SimpleCookie(headers.get("cookie", "")).get("visitor")
        visitor, new_token = await run_in_threadpool(self._visitor, cookie.value if cookie else None)
        if visitor is None:
            return await JSONResponse({"detail": "The demo is full right now. Please try again in a few minutes."}, 503)(scope, receive, send)

        async def send_with_cookie(message):
            if new_token and message["type"] == "http.response.start":
                # Lax, not Strict, so the visitor is still recognised when OpenRouter sends them back here.
                MutableHeaders(scope=message).append("Set-Cookie", f"visitor={new_token}; Path=/; HttpOnly; SameSite=Lax; Max-Age={config.SESSION_HOURS * 3600}"
                                                     + ("; Secure" if config.COOKIE_SECURE else ""))
            await send(message)

        await visitor.app(scope, receive, send_with_cookie)


app = PublicDemo()
