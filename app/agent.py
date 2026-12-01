"""The agent loop. This is the heart of the project, and it is short on purpose.

For each customer message:
  1. Send the conversation + tool list to Gemini.
  2. If Gemini asks to call functions, run them, append the results, and go back to 1.
  3. Otherwise Gemini has written its reply to the customer: return it.

Everything else here is the production hygiene around that loop: a step
limit, safety-block handling, error recovery, token tracking and tracing.
"""

import time
from dataclasses import dataclass, field

from google import genai
from google.genai import errors, types

from . import config
from .prompts import SYSTEM_PROMPT, session_context
from .tools import TOOLS, ToolContext, execute_tool
from .tracing import Tracer, estimate_cost

FALLBACK_REPLY = (
    "I'm sorry, I couldn't finish that. I've passed your request to a human colleague, "
    "who will contact you within 24 hours."
)
ERROR_REPLY = "Sorry, I'm having trouble right now. Please try again in a moment."

# Finish reasons meaning "the model was blocked", not "the model is done".
BLOCKED = {"SAFETY", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII", "RECITATION", "MODEL_ARMOR"}
# Finish reasons where retrying the same request usually works.
RETRYABLE = {"MALFORMED_FUNCTION_CALL", "MALFORMED_RESPONSE", "UNEXPECTED_TOOL_CALL"}

FUNCTION_DECLARATIONS = [
    types.FunctionDeclaration(name=t["name"], description=t["description"], parameters_json_schema=t["parameters"])
    for t in TOOLS
]


def make_client() -> genai.Client:
    """Gemini client that reads GEMINI_API_KEY and retries 429s/5xx with backoff."""
    retry = types.HttpRetryOptions(attempts=6, initial_delay=2.0, max_delay=60.0, http_status_codes=[429, 500, 503, 504])
    return genai.Client(http_options=types.HttpOptions(retry_options=retry))


@dataclass
class AgentReply:
    text: str
    actions: list[dict] = field(default_factory=list)  # tool calls made this turn
    input_tokens: int = 0
    output_tokens: int = 0  # includes thinking tokens
    cached_tokens: int = 0
    cost_usd: float = 0.0
    latency_s: float = 0.0
    model_calls: int = 0


class SupportAgent:
    """One conversation with one logged-in customer."""

    def __init__(self, conn, customer_id: str, client: genai.Client | None = None, trace: bool = True):
        row = conn.execute("SELECT name FROM customers WHERE id = ?", (customer_id,)).fetchone()
        if row is None:
            raise ValueError(f"Unknown customer {customer_id}")
        self.client = client or make_client()
        self.ctx = ToolContext(conn=conn, customer_id=customer_id, today=config.TODAY)
        self.config = types.GenerateContentConfig(
            # Stable policy prompt first, per-session facts after it.
            system_instruction=SYSTEM_PROMPT + "\n" + session_context(row["name"], customer_id, config.TODAY),
            tools=[types.Tool(function_declarations=FUNCTION_DECLARATIONS)],
            # We run the loop ourselves, so turn off the SDK's automatic function calling.
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            # include_thoughts returns a readable summary of the model's reasoning for the trace.
            thinking_config=types.ThinkingConfig(thinking_level=config.THINKING_LEVEL.upper(), include_thoughts=True),
            max_output_tokens=config.MAX_OUTPUT_TOKENS,
        )
        self.history: list[types.Content] = []
        self.tracer = Tracer(enabled=trace)
        self.tracer.log("session_start", customer_id=customer_id, model=config.MODEL, thinking=config.THINKING_LEVEL)

    def _call_model(self) -> types.GenerateContentResponse:
        return self.client.models.generate_content(model=config.MODEL, contents=self.history, config=self.config)

    def chat(self, user_text: str) -> AgentReply:
        start = time.perf_counter()
        turn_start = len(self.history)
        reply = AgentReply(text="")
        self.history.append(types.Content(role="user", parts=[types.Part(text=user_text)]))
        self.tracer.log("user_message", text=user_text)

        try:
            for _ in range(config.MAX_AGENT_STEPS):
                t0 = time.perf_counter()
                response = self._call_model()
                finish = self._record_usage(reply, response, time.perf_counter() - t0)
                candidate = response.candidates[0] if response.candidates else None

                if candidate is None or finish in BLOCKED:
                    reply.text = FALLBACK_REPLY
                    self._escalate("other", f"Model response was blocked ({finish}). Last customer message: {user_text!r}")
                    self.history.append(types.Content(role="model", parts=[types.Part(text=FALLBACK_REPLY)]))
                    break
                if finish in RETRYABLE or not (candidate.content and candidate.content.parts):
                    continue  # bad generation: try again (counts toward the step limit)

                # Append the model's turn unchanged. It carries "thought signatures" that
                # Gemini needs to see again to keep its reasoning across function calls.
                self.history.append(candidate.content)

                if response.function_calls:
                    self.history.append(self._run_tools(response.function_calls, reply))
                    continue

                text = "".join(p.text for p in candidate.content.parts if p.text and not p.thought).strip()
                reply.text = text or (ERROR_REPLY if finish == "MAX_TOKENS" else FALLBACK_REPLY)
                break
            else:
                # Hit MAX_AGENT_STEPS: stop, hand off to a human, close the turn cleanly.
                reply.text = FALLBACK_REPLY
                self._escalate("tool_failure", f"Agent hit the step limit. Last customer message: {user_text!r}")
                self.history.append(types.Content(role="model", parts=[types.Part(text=FALLBACK_REPLY)]))

        except errors.APIError as e:
            # Roll the conversation back to before this turn so the history stays valid.
            # The database is the source of truth, so any tool that already ran is still
            # visible to the model next turn via get_order.
            del self.history[turn_start:]
            self.tracer.log("api_error", code=e.code, error=str(e)[:500])
            reply.text = ERROR_REPLY

        reply.latency_s = round(time.perf_counter() - start, 2)
        self.tracer.log("assistant_reply", text=reply.text, latency_s=reply.latency_s,
                        input_tokens=reply.input_tokens, output_tokens=reply.output_tokens)
        return reply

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
        cost = estimate_cost(config.MODEL, prompt, output, cached)
        reply.cost_usd += cost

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
            cost_usd=round(cost, 6),
            latency_s=round(seconds, 2),
        )
        return finish

    def _escalate(self, reason: str, summary: str) -> None:
        execute_tool(self.ctx, "escalate_to_human", {"reason": reason, "summary": summary})
