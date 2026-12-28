"""The agent loop.

For each customer message:
  1. Send the conversation + tool list to Gemini.
  2. If Gemini asks to call functions, run them, append the results, and go back to 1.
  3. Otherwise Gemini has written its reply to the customer: return it.

The rest deals with what goes wrong around that loop: runaway steps, blocked or empty
responses, and API or network failures halfway through a turn.
"""

import logging
import time
from dataclasses import dataclass, field

from google import genai
from google.genai import errors, types

from . import config, db
from .prompts import PROMPTS, session_context
from .tools import TOOLS, ToolContext, execute_tool
from .tracing import Tracer

log = logging.getLogger(__name__)

# Only sent once a ticket really exists (see _hand_off).
FALLBACK_REPLY = "I'm sorry, I couldn't finish that. I've passed your request to our support team (ticket #{ticket})."
ERROR_REPLY = "Sorry, I'm having trouble right now. Please try again in a moment."
RECEIPT_NOTE = "I had trouble finishing my reply, but this part went through: "

# Finish reasons meaning "the model was blocked", not "the model is done".
BLOCKED = {"SAFETY", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII", "RECITATION", "MODEL_ARMOR"}
# Finish reasons where retrying the same request usually works.
RETRYABLE = {"MALFORMED_FUNCTION_CALL", "MALFORMED_RESPONSE", "UNEXPECTED_TOOL_CALL"}

FUNCTION_DECLARATIONS = [
    types.FunctionDeclaration(name=t["name"], description=t["description"], parameters_json_schema=t["parameters"])
    for t in TOOLS
]


def make_client(patient: bool = False) -> genai.Client:
    """Gemini client that reads GEMINI_API_KEY and retries 429s, 5xx and timeouts with backoff.
    A customer is waiting, so it gives up after a few seconds of retries; the evals are patient."""
    attempts, max_delay = (6, 60.0) if patient else (3, 5.0)
    retry = types.HttpRetryOptions(attempts=attempts, initial_delay=2.0, max_delay=max_delay, http_status_codes=[429, 500, 503, 504])
    return genai.Client(http_options=types.HttpOptions(retry_options=retry, timeout=config.MODEL_TIMEOUT_S * 1000))


@dataclass
class AgentReply:
    text: str
    actions: list[dict] = field(default_factory=list)  # tool calls made this turn
    input_tokens: int = 0
    output_tokens: int = 0  # includes thinking tokens
    cached_tokens: int = 0
    latency_s: float = 0.0
    model_calls: int = 0
    failure: str | None = None  # "api" (Gemini or the network) or "internal" (a bug here)

    @property
    def completed(self) -> list[str]:
        """What this turn has actually changed, in words."""
        return [a["result"]["message"] for a in self.actions if a["result"].get("ok") and "message" in a["result"]]


def _is_api_failure(e: Exception) -> bool:
    """Gemini errors, plus the timeouts and dropped connections the SDK passes through."""
    return isinstance(e, (errors.APIError, OSError)) or any(c.__module__.startswith("httpx") for c in type(e).__mro__)


class SupportAgent:
    """One conversation with one logged-in customer."""

    def __init__(self, conn, customer_id: str, client: genai.Client | None = None, trace: bool = True,
                 prompt: str = "full"):
        row = conn.execute("SELECT name FROM customers WHERE id = ?", (customer_id,)).fetchone()
        if row is None:
            raise ValueError(f"Unknown customer {customer_id}")
        self.client = client or make_client()
        self.tracer = Tracer(enabled=trace)
        self.ctx = ToolContext(conn=conn, customer_id=customer_id, today=config.TODAY, conversation_id=self.tracer.session_id, turn=0)
        self.config = types.GenerateContentConfig(
            # Stable policy prompt first, per-session facts after it.
            system_instruction=PROMPTS[prompt] + "\n" + session_context(row["name"], customer_id, config.TODAY),
            tools=[types.Tool(function_declarations=FUNCTION_DECLARATIONS)],
            # We run the loop ourselves, so turn off the SDK's automatic function calling.
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            # include_thoughts returns a readable summary of the model's reasoning for the trace.
            thinking_config=types.ThinkingConfig(thinking_level=config.THINKING_LEVEL.upper(), include_thoughts=True),
            max_output_tokens=config.MAX_OUTPUT_TOKENS,
        )
        self.history: list[types.Content] = []
        self.last_error: str | None = None  # last API error, for callers that need the detail
        self.tracer.log("session_start", customer_id=customer_id, model=config.MODEL, thinking=config.THINKING_LEVEL, prompt=prompt)

    def _call_model(self) -> types.GenerateContentResponse:
        return self.client.models.generate_content(model=config.MODEL, contents=self.history, config=self.config)

    def chat(self, user_text: str) -> AgentReply:
        start = time.perf_counter()
        turn_start = len(self.history)
        reply = AgentReply(text="")
        self.ctx.turn += 1
        self.history.append(types.Content(role="user", parts=[types.Part(text=user_text)]))
        self.tracer.log("user_message", text=user_text)
        self._keep("customer", user_text)

        try:
            self._run_turn(user_text, reply)
        except Exception as e:
            reply.failure = "api" if _is_api_failure(e) else "internal"
            if reply.failure == "internal":
                log.exception("agent turn failed")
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
            finish = self._record_usage(reply, response, time.perf_counter() - t0)
            candidate = response.candidates[0] if response.candidates else None

            if candidate is None or finish in BLOCKED:
                return self._hand_off(reply, "other", f"Model response was blocked ({finish}). Last customer message: {user_text!r}")
            if finish in RETRYABLE or not (candidate.content and candidate.content.parts):
                continue  # bad generation: try again (counts toward the step limit)

            # Append the model's turn unchanged. It carries "thought signatures" that
            # Gemini needs to see again to keep its reasoning across function calls.
            self.history.append(candidate.content)

            if response.function_calls:
                self.history.append(self._run_tools(response.function_calls, reply))
                continue

            reply.text = "".join(p.text for p in candidate.content.parts if p.text and not p.thought).strip()
            if not reply.text:
                self.history.pop()  # an empty model turn is no use to later calls
                self._hand_off(reply, "other", f"The model returned no text ({finish}). Last customer message: {user_text!r}")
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
        self.history.append(types.Content(role="model", parts=[types.Part(text=reply.text)]))

    def _recover(self, user_text: str, reply: AgentReply, turn_start: int) -> None:
        """Leave a valid history behind. If something was already changed, both the customer and
        the model's memory must include it, or the next "please try again" would repeat it."""
        self.ctx.drop_unseen_proposals()
        del self.history[turn_start:]
        done = reply.completed
        reply.text = RECEIPT_NOTE + " ".join(done) if done else ERROR_REPLY
        if done:
            self.history += [types.Content(role="user", parts=[types.Part(text=user_text)]),
                             types.Content(role="model", parts=[types.Part(text=reply.text)])]

    # --- helpers ----------------------------------------------------------
    def _run_tools(self, calls: list[types.FunctionCall], reply: AgentReply) -> types.Content:
        # Gemini may request several functions at once; all results go back in ONE turn,
        # in the same order, each matched to its call by name and id.
        parts = []
        for call in calls:
            args = dict(call.args or {})
            t0 = time.perf_counter()
            result, is_error = execute_tool(self.ctx, call.name, args)
            action = {"tool": call.name, "input": args, "result": result, "is_error": is_error}
            reply.actions.append(action)
            self.tracer.log("tool_call", **action, latency_ms=round((time.perf_counter() - t0) * 1000, 1))
            # Gemini expects {"output": ...} for success and {"error": ...} for failures.
            payload = {"error": result} if is_error else {"output": result}
            parts.append(types.Part(function_response=types.FunctionResponse(id=call.id, name=call.name, response=payload)))
        return types.Content(role="user", parts=parts)

    def _record_usage(self, reply: AgentReply, response: types.GenerateContentResponse, seconds: float) -> str:
        u = response.usage_metadata
        prompt = (u.prompt_token_count or 0) if u else 0
        output = ((u.candidates_token_count or 0) + (u.thoughts_token_count or 0)) if u else 0
        cached = (u.cached_content_token_count or 0) if u else 0
        reply.model_calls += 1
        reply.input_tokens += prompt
        reply.output_tokens += output
        reply.cached_tokens += cached

        candidate = response.candidates[0] if response.candidates else None
        finish = candidate.finish_reason.name if candidate and candidate.finish_reason else "NONE"
        parts = (candidate.content.parts or []) if candidate and candidate.content else []
        self.tracer.log(
            "model_call",
            model=config.MODEL,
            finish_reason=finish,
            function_calls=[c.name for c in response.function_calls or []],
            thought_summary=[p.text for p in parts if p.thought and p.text],
            input_tokens=prompt,
            output_tokens=output,
            cached_tokens=cached,
            latency_s=round(seconds, 2),
        )
        return finish
