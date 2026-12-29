"""Run Claude through the `claude` command and your own login, instead of the Claude API.

    CLAUDE_BACKEND=cli uvicorn app.server:app
    CLAUDE_BACKEND=cli python -m evals.run_evals --trials 3

For your own machine only: it uses the login and usage limits of the person running it. Anything
other people use needs the API.

Claude Code is used purely as a model. Its own tools, settings and MCP servers are off, and every
call is a fresh process that sees only what is sent here. The loop, prompt, tools and policy are the
same as with the API. What differs is how a tool is called: the API has tool use built in; here the
model gets the same tool schemas as text and answers in JSON. An eval score made one way therefore
belongs to that way.
"""

import json
import os
import subprocess
import tempfile
import uuid

from anthropic.types import Message, TextBlock, ToolUseBlock, Usage

TIMEOUT_S = 120

TOOL_PROTOCOL = """

## Output format
Your output is read by a program, so it must be exactly one JSON object and nothing else, in one of two forms:
{"tool_calls": [{"name": "<tool>", "args": {...}}]}   to use tools. You are then called again with their results.
{"reply": "<message>"}   to answer the customer and end your turn.
This JSON is the only way to use a tool, and it always works: every tool below is available.

Tools, with the JSON Schema of their arguments:
"""


class ClaudeError(OSError):
    """An OSError, so the agent treats it like any other failed API call."""


class PlanLimit(ClaudeError):
    """The plan's usage limit is reached; retrying soon won't help."""


def parse_step(text: str) -> list[TextBlock | ToolUseBlock]:
    """The model's step as content blocks, or [] if it isn't in the agreed format."""
    text = text.strip().removeprefix("```json").removeprefix("```").removesuffix("```")
    try:
        step = json.loads(text, strict=False)  # allows a raw line break inside a reply
        if step.get("tool_calls"):
            return [ToolUseBlock(type="tool_use", id=f"toolu_{uuid.uuid4().hex}", name=c["name"], input=c.get("args") or {})
                    for c in step["tool_calls"]]
        return [TextBlock(type="text", text=step["reply"])]
    except (ValueError, KeyError, TypeError, AttributeError):
        return []


def render(messages: list[dict], with_tools: bool) -> str:
    """The conversation as text. The model wrote the "assistant" turns; everything else came from outside."""
    if not with_tools and len(messages) == 1:
        return messages[0]["content"]  # a single question, not a conversation
    lines, tool_names = [], {}
    for m in messages:
        blocks = [{"type": "text", "text": m["content"]}] if isinstance(m["content"], str) else m["content"]
        for b in blocks:
            b = b if isinstance(b, dict) else b.model_dump()
            if b["type"] == "tool_use":
                tool_names[b["id"]] = b["name"]
                lines.append(f"[You called {b['name']}] {json.dumps(b['input'], ensure_ascii=False)}")
            elif b["type"] == "tool_result":
                outcome = "error" if b["is_error"] else "output"
                lines.append(f'[Result of {tool_names[b["tool_use_id"]]}] {{"{outcome}": {b["content"]}}}')
            elif b["type"] == "text" and b["text"]:
                lines.append(f"[{'You' if m['role'] == 'assistant' else 'Customer' if with_tools else 'Them'}] {b['text']}")
    return "\n\n".join(lines) + "\n\nGive your next " + ("step." if with_tools else "message only, without a label.")


def ask(model: str, system: str, prompt: str, effort: str, schema: dict | None) -> tuple[str, dict]:
    """One call. Returns (text, usage)."""
    command = ["claude", "-p", "--model", model, "--effort", effort, "--tools", "", "--strict-mcp-config",
               "--setting-sources", "", "--no-session-persistence", "--output-format", "json", "--system-prompt", system]
    if schema:
        command += ["--json-schema", json.dumps(schema)]
    env = {k: v for k, v in os.environ.items() if k not in ("CLAUDECODE", "ANTHROPIC_API_KEY")}  # the plan, never a paid key
    try:
        # An empty folder, so nothing from this project reaches the model.
        with tempfile.TemporaryDirectory() as empty:
            done = subprocess.run(command, input=prompt, capture_output=True, text=True, timeout=TIMEOUT_S, env=env, cwd=empty)
    except subprocess.TimeoutExpired:
        raise ClaudeError(f"no answer in {TIMEOUT_S} s") from None
    try:
        out = json.loads(done.stdout)
    except ValueError:
        out = {"is_error": True, "result": (done.stdout + done.stderr)[:300]}
    if out.get("is_error") or (schema and out.get("structured_output") is None):
        message = str(out.get("result"))[:300]
        limited = out.get("api_error_status") == 429 or "limit" in message.lower()
        raise PlanLimit(f"PlanLimit: {message}") if limited else ClaudeError(message)
    return json.dumps(out["structured_output"]) if schema else out["result"], out["usage"]


class ClaudeCliClient:
    """Stands in for anthropic.Anthropic: the one method the agent and the evals use."""

    def __init__(self):
        self.messages = self

    def create(self, *, model: str, system: str, messages: list[dict], output_config: dict, tools: list[dict] | None = None,
               **api_only) -> Message:
        """`api_only`: max_tokens, thinking and cache_control, which the command has no setting for."""
        if tools:
            specs = [{"name": t["name"], "description": t["description"], "arguments": t["input_schema"]} for t in tools]
            system += TOOL_PROTOCOL + "\n".join(json.dumps(s, ensure_ascii=False) for s in specs)
        schema = output_config.get("format", {}).get("schema")
        text, usage = ask(model, system, render(messages, bool(tools)), output_config["effort"], schema)
        content = parse_step(text) if tools else [TextBlock(type="text", text=text)]
        if not content:
            stop = "schema_enforcement_failed"  # the agent loop retries this, as it would with the API
        else:
            stop = "tool_use" if content[0].type == "tool_use" else "end_turn"
        return Message(id=f"msg_{uuid.uuid4().hex}", type="message", role="assistant", model=model, content=content,
                       stop_reason=stop, usage=Usage.model_validate({k: usage.get(k) or 0 for k in (
                           "input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")}))
