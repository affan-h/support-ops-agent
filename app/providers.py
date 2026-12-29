"""Models a visitor to the public demo can bring: Claude, Gemini, or anything on OpenRouter.

Claude uses the Anthropic SDK. Gemini and OpenRouter share one adapter, because both speak the
OpenAI chat-completions format; it takes and returns the Anthropic shapes, so the agent loop is the
same for every model. Addresses are fixed here: a visitor chooses a provider, never a URL.
"""

import json
import re
import time
import uuid

import anthropic
import httpx2 as httpx  # installed with the Anthropic SDK
from anthropic.types import Message, TextBlock, ToolUseBlock, Usage

from . import config

# base address, a request that needs a valid key but costs nothing, default model
OPENAI_STYLE = {
    "openrouter": ("https://openrouter.ai/api/v1", "/key", "z-ai/glm-5.3:free"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai", "/models", "gemini-3.5-flash-lite"),
}
CLAUDE_MODELS = ("claude-haiku-5-5", "claude-sonnet-5-6", "claude-opus-5-6")  # the ones that accept the agent's settings
MODEL_ID = re.compile(r"[\w./:-]{1,100}")
OPENROUTER_EXCHANGE = "https://openrouter.ai/api/v1/auth/keys"
RETRY_AFTER_S = (1, 3)  # waits before trying a busy provider again


class ProviderError(OSError):
    """An OSError, so the agent treats it like any other failed API call. Never holds the key."""

    def __init__(self, status_code: int | None, message: str = ""):
        super().__init__(f"provider error {status_code}: {message[:200]}")
        self.status_code = status_code


def explain(e: Exception | None, connecting: bool = False) -> str:
    """What a visitor can do about a failed call. Says nothing about the server's own errors."""
    status = getattr(e, "status_code", None)
    if connecting and status in (400, 403):
        status = 401  # the check sends nothing but the key (Gemini answers 400 to a bad one)
    if status == 402 or "credit balance" in str(e):
        return "Your AI account has no credit for this model. Choose a free model, or add credit with the provider."
    return {
        400: "The provider rejected the request. Try another model.",
        401: "The provider refused this key. Connect again.",
        403: "The provider refused this key or this model. Connect again, or choose another model.",
        404: "This model isn't available. Choose another one.",
        429: "The provider's rate limit or free quota is used up. Wait a little, or choose another model.",
    }.get(status, "The AI provider isn't answering. Try again in a moment.")


class OpenAIStyleClient:
    """Stands in for anthropic.Anthropic: the one method the agent uses."""

    def __init__(self, base_url: str, key: str, transport: httpx.BaseTransport | None = None):
        self.messages = self
        self._http = httpx.Client(base_url=base_url, headers={"Authorization": f"Bearer {key}"}, timeout=60, transport=transport)

    def request(self, method: str, path: str, body: dict | None = None) -> dict:
        for wait in (*RETRY_AFTER_S, None):
            try:
                r = self._http.request(method, path, json=body)
                data = r.json()
            except httpx.TransportError as e:
                status, data = None, {"error": type(e).__name__}
            except ValueError:
                status, data = r.status_code, {"error": "the answer wasn't JSON"}
            else:
                status = r.status_code
                if status < 400 and not (isinstance(data, dict) and data.get("error")):
                    return data
                if isinstance(data, list):  # Gemini wraps some errors in a list
                    data = data[0] if data else {}
                error = data.get("error")
                if status < 400:  # OpenRouter can report a failed model inside a 200
                    status = error.get("code") if isinstance(error, dict) and isinstance(error.get("code"), int) else 502
            if wait is None or (status and status < 500 and status != 429):
                raise ProviderError(status, str(data.get("error")))
            time.sleep(wait)

    def create(self, *, model: str, system: str, messages: list[dict], tools: list[dict], max_tokens: int, **claude_only) -> Message:
        """`claude_only`: thinking, effort and caching settings the others have no equal for."""
        data = self.request("POST", "/chat/completions", {
            "model": model, "max_tokens": max_tokens,
            "messages": [{"role": "system", "content": system}, *(m for turn in messages for m in to_openai(turn))],
            "tools": [{"type": "function", "function": {"name": t["name"], "description": t["description"], "parameters": t["input_schema"]}}
                      for t in tools],
        })
        choice = (data.get("choices") or [{}])[0]
        content, stop = from_openai(choice.get("message") or {}, choice.get("finish_reason"))
        usage = data.get("usage") or {}
        return Message(id=f"msg_{uuid.uuid4().hex}", type="message", role="assistant", model=model, content=content, stop_reason=stop,
                       usage=Usage(input_tokens=usage.get("prompt_tokens") or 0, output_tokens=usage.get("completion_tokens") or 0))


def from_openai(message: dict, finish: str | None) -> tuple[list, str]:
    """An OpenAI-style answer as Claude content blocks and a stop reason."""
    if finish in ("length", "content_filter"):
        return [], "max_tokens" if finish == "length" else "refusal"
    # Some models need parts of their own message back exactly as sent (Gemini's thought signatures,
    # OpenRouter's reasoning details), so the original travels with the first block.
    raw = {k: message[k] for k in ("content", "tool_calls", "reasoning_details") if message.get(k)}
    if not message.get("tool_calls"):
        text = message.get("content")
        return ([TextBlock(type="text", text=text, raw=raw)] if isinstance(text, str) and text else []), "end_turn"
    blocks = []
    try:
        for call in message["tool_calls"]:
            args = json.loads(call["function"].get("arguments") or "{}")
            if not isinstance(args, dict):
                raise ValueError("arguments must be an object")
            call["id"] = call.get("id") or f"call_{uuid.uuid4().hex}"
            blocks.append(ToolUseBlock(type="tool_use", id=call["id"], name=call["function"]["name"], input=args))
    except (ValueError, KeyError, TypeError):
        return [], "schema_enforcement_failed"  # the agent loop tries again
    blocks[0].raw = raw
    return blocks, "tool_use"


def to_openai(turn: dict) -> list[dict]:
    """One turn of our history as OpenAI-style messages."""
    content = turn["content"]
    if isinstance(content, str):
        return [{"role": turn["role"], "content": content}]
    if turn["role"] == "assistant":
        return [{"role": "assistant", "content": None, **content[0].raw}]
    return [{"role": "tool", "tool_call_id": b["tool_use_id"], "content": b["content"]} for b in content]


def connect(provider: str, key: str, model: str | None, transport: httpx.BaseTransport | None = None) -> tuple[object, str]:
    """A client and model name for a visitor's key, after checking that the key works. The check is free."""
    if provider == "claude":
        model = model or CLAUDE_MODELS[0]
        if model not in CLAUDE_MODELS:
            raise ValueError("Choose one of the listed Claude models.")
        http = anthropic.DefaultHttpxClient(transport=transport) if transport else None
        # The address is set here, so nothing in the server's environment can redirect a visitor's key.
        client = anthropic.Anthropic(api_key=key, base_url="https://api.anthropic.com", timeout=config.MODEL_TIMEOUT_S, http_client=http)
        client.models.list(limit=1)
        return client, model
    base_url, check, default = OPENAI_STYLE[provider]
    model = model or default
    if not MODEL_ID.fullmatch(model):
        raise ValueError("That isn't a valid model name.")
    client = OpenAIStyleClient(base_url, key, transport)
    client.request("GET", check)
    return client, model


def openrouter_key(code: str, verifier: str) -> str:
    """Finish "Sign in with OpenRouter": swap the one-time code for a key on the visitor's own account."""
    try:
        r = httpx.post(OPENROUTER_EXCHANGE, json={"code": code, "code_verifier": verifier, "code_challenge_method": "S256"}, timeout=20)
        return r.json()["key"]
    except (httpx.HTTPError, ValueError, KeyError, TypeError):
        raise ProviderError(None, "sign-in failed") from None
