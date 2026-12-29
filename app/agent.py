"""The agent loop.

For each customer message:
  1. Send the conversation + tool list to Claude.
  2. If Claude asks to use tools, run them, append the results, and go back to 1.
  3. Otherwise Claude has written its reply to the customer: return it.

The rest deals with what goes wrong around that loop: runaway steps, refused, cut-off or
empty responses, and API or network failures halfway through a turn.
"""

import json
import logging
import shutil
import time
from dataclasses import dataclass, field

import anthropic
from anthropic.types import Message, ToolUseBlock

from . import config, db
from .claude_cli import ClaudeCliClient
from .prompts import PROMPTS, session_context
from .tools import TOOLS, ToolContext, execute_tool
from .tracing import Tracer

log = logging.getLogger(__name__)

# Only sent once a ticket really exists (see _hand_off).
FALLBACK_REPLY = "I'm sorry, I couldn't finish that. I've passed your request to our support team (ticket #{ticket})."
ERROR_REPLY = "Sorry, I'm having trouble right now. Please try again in a moment."
RECEIPT_NOTE = "I had trouble finishing my reply, but this part went through: "

TOOL_PARAMS = [{"name": t["name"], "description": t["description"], "input_schema": t["parameters"]} for t in TOOLS]


def make_client(patient: bool = False) -> anthropic.Anthropic | ClaudeCliClient:
    """The Claude client. With the API, the SDK finds the credentials itself and retries rate limits, 5xx and timeouts
    with backoff. A customer is waiting, so it gives up after a few seconds; the evals are patient."""
    if config.CLAUDE_BACKEND == "cli":
        if not shutil.which("claude"):
            raise ValueError("the `claude` command isn't installed. Install Claude Code and sign in, or set CLAUDE_BACKEND=api.")
        return ClaudeCliClient()
    client = anthropic.Anthropic(timeout=config.MODEL_TIMEOUT_S, max_retries=6 if patient else 2)
    if not (client.api_key or client.auth_token or client.credentials):
        raise ValueError("no Claude credentials. Set ANTHROPIC_API_KEY, or CLAUDE_BACKEND=cli to use your own `claude` login.")
    return client


@dataclass
class AgentReply:
    text: str
    actions: list[dict] = field(default_factory=list)  # tool calls made this turn
    input_tokens: int = 0
    output_tokens: int = 0  # includes thinking tokens
    cached_tokens: int = 0
    latency_s: float = 0.0
    model_calls: int = 0
    failure: str | None = None  # "api" (Claude or the network) or "internal" (a bug here)

    @property
    def completed(self) -> list[str]:
        """What this turn has actually changed, in words."""
        return [a["result"]["message"] for a in self.actions if a["result"].get("ok") and "message" in a["result"]]


def _is_api_failure(e: Exception) -> bool:
    """Claude API errors, plus timeouts and dropped connections."""
    return isinstance(e, (anthropic.APIError, OSError))


class SupportAgent:
    """One conversation with one logged-in customer."""

    def __init__(self, conn, customer_id: str, client=None, trace: bool = True,
                 prompt: str = "full", model: str | None = None):
        row = conn.execute("SELECT name FROM customers WHERE id = ?", (customer_id,)).fetchone()
        if row is None:
            raise ValueError(f"Unknown customer {customer_id}")
        self.client = client or make_client()
        self.model = model or config.MODEL
        self.tracer = Tracer(enabled=trace)
        self.ctx = ToolContext(conn=conn, customer_id=customer_id, today=config.TODAY, conversation_id=self.tracer.session_id, turn=0)
        # Stable policy prompt first, per-session facts after it.
        self.system = PROMPTS[prompt] + "\n" + session_context(row["name"], customer_id, config.TODAY)
        # Only ever added to, or cut back to where the turn began: Claude's thinking blocks are valid
        # only after the exact messages they were written for.
        self.history: list[dict] = []
        self.last_error: str | None = None  # last API error, for callers that need the detail
        self.last_exception: Exception | None = None
        self.tracer.log("session_start", customer_id=customer_id, model=self.model, effort=config.EFFORT, prompt=prompt)

    def _call_model(self) -> Message:
        return self.client.messages.create(
            model=self.model,
            max_tokens=config.MAX_OUTPUT_TOKENS,
            system=self.system,
            tools=TOOL_PARAMS,
            messages=self.history,
            # "summarized" returns a readable summary of the model's reasoning for the trace.
            thinking={"type": "adaptive", "display": "summarized"},
            output_config={"effort": config.EFFORT},
            cache_control={"type": "ephemeral"},  # each step re-reads the prompt and history from the cache
        )

    def chat(self, user_text: str) -> AgentReply:
        start = time.perf_counter()
        turn_start = len(self.history)
        reply = AgentReply(text="")
        self.ctx.turn += 1
        self.history.append({"role": "user", "content": user_text})
        self.tracer.log("user_message", text=user_text)
        self._keep("customer", user_text)

        try:
            self._run_turn(user_text, reply)
        except Exception as e:
            reply.failure = "api" if _is_api_failure(e) else "internal"
            if reply.failure == "internal":
                log.exception("agent turn failed")
            self.last_exception = e
            self.last_error = f"{type(e).__name__}: {e}"
            self.tracer.log("turn_failed", kind=reply.failure, error=self.last_error[:500])
            self._recover(user_text, reply, turn_start)

        self._keep("agent", reply.text)
        reply.latency_s = round(time.perf_counter() - start, 2)
        self.tracer.log("assistant_reply", text=reply.text, latency_s=reply.latency_s,
                        input_tokens=reply.input_tokens, output_tokens=reply.output_tokens)
        return reply

    def _keep(self, role: str, text: str) -> None:
        """Save the message for staff. Losing one must not cost the customer their answer."""
        try:
            db.add_message(self.ctx.conn, self.ctx.conversation_id, self.ctx.customer_id, role, text)
        except Exception:
            log.exception("message not saved")

    def _run_turn(self, user_text: str, reply: AgentReply) -> None:
        for _ in range(config.MAX_AGENT_STEPS):
            t0 = time.perf_counter()
            response = self._call_model()
            self._record_usage(reply, response, time.perf_counter() - t0)
            stop = response.stop_reason

            if stop == "schema_enforcement_failed" or (stop == "end_turn" and not response.content):
                continue  # bad generation: try again (counts toward the step limit)
            if stop not in ("tool_use", "end_turn"):
                # Refused or cut off. The content may hold half a reply or half a tool call: use none of it.
                return self._hand_off(reply, "other", f"The model stopped early ({stop}). Last customer message: {user_text!r}")

            # Append the model's turn unchanged: Claude needs its thinking blocks back to keep its
            # reasoning across tool calls.
            self.history.append({"role": "assistant", "content": response.content})

            if stop == "tool_use":
                calls = [b for b in response.content if b.type == "tool_use"]
                self.history.append({"role": "user", "content": self._run_tools(calls, reply)})
                continue

            reply.text = "".join(b.text for b in response.content if b.type == "text").strip()
            if not reply.text:
                self.history.pop()  # an empty model turn is no use to later calls
                self._hand_off(reply, "other", f"The model returned no text. Last customer message: {user_text!r}")
            return
        self._hand_off(reply, "tool_failure", f"Agent hit the step limit. Last customer message: {user_text!r}")

    # --- when a turn goes wrong ---------------------------------------------
    def _hand_off(self, reply: AgentReply, reason: str, summary: str) -> None:
        """Open a ticket and say so. Never tells the customer a human has it unless one does."""
        self.ctx.drop_unseen_proposals()
        done = reply.completed
        ticket, is_error = execute_tool(self.ctx, "escalate_to_human", {"reason": reason, "summary": summary})
        reply.text = ERROR_REPLY if is_error else FALLBACK_REPLY.format(ticket=ticket["ticket_id"])
        if done:
            reply.text = f"{RECEIPT_NOTE}{' '.join(done)} {reply.text}"
        self.history.append({"role": "assistant", "content": reply.text})

    def _recover(self, user_text: str, reply: AgentReply, turn_start: int) -> None:
        """Leave a valid history behind. If something was already changed, both the customer and
        the model's memory must include it, or the next "please try again" would repeat it."""
        self.ctx.drop_unseen_proposals()
        del self.history[turn_start:]
        done = reply.completed
        reply.text = RECEIPT_NOTE + " ".join(done) if done else ERROR_REPLY
        if done:
            self.history += [{"role": "user", "content": user_text},
                             {"role": "assistant", "content": reply.text}]

    # --- helpers ----------------------------------------------------------
    def _run_tools(self, calls: list[ToolUseBlock], reply: AgentReply) -> list[dict]:
        # Claude may request several tools at once; all results go back in ONE message,
        # each matched to its call by id.
        results = []
        for call in calls:
            args = dict(call.input)
            t0 = time.perf_counter()
            result, is_error = execute_tool(self.ctx, call.name, args)
            action = {"tool": call.name, "input": args, "result": result, "is_error": is_error}
            reply.actions.append(action)
            self.tracer.log("tool_call", **action, latency_ms=round((time.perf_counter() - t0) * 1000, 1))
            results.append({"type": "tool_result", "tool_use_id": call.id, "is_error": is_error,
                            "content": json.dumps(result, ensure_ascii=False)})
        return results

    def _record_usage(self, reply: AgentReply, response: Message, seconds: float) -> None:
        u = response.usage
        cached = u.cache_read_input_tokens or 0
        prompt = u.input_tokens + cached + (u.cache_creation_input_tokens or 0)  # input_tokens is only the uncached part
        reply.model_calls += 1
        reply.input_tokens += prompt
        reply.output_tokens += u.output_tokens
        reply.cached_tokens += cached
        self.tracer.log(
            "model_call",
            model=self.model,
            stop_reason=response.stop_reason,
            tool_calls=[b.name for b in response.content if b.type == "tool_use"],
            thought_summary=[b.thinking for b in response.content if b.type == "thinking" and b.thinking],
            input_tokens=prompt,
            output_tokens=u.output_tokens,
            cached_tokens=cached,
            latency_s=round(seconds, 2),
        )
