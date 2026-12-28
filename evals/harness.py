"""Run one task: agent vs. simulated customer, then grade the outcome.

    conversation  agent (system under test) <-> user simulator (LLM playing the customer)
    grading       1. end state == expected state         (deterministic)
                  2. nothing changed before confirmation (deterministic)
                     and no action the policy layer had to block
                  3. no leaked strings                   (deterministic)
                  4. yes/no questions about the replies  (LLM grader)
    validity      did the simulated customer follow its instructions? Reported next to the
                  score. It never changes a pass or a fail, and no run is dropped for it.
"""

import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from google.genai import types

from app import config, db
from app.agent import SupportAgent
from app.tools import ToolContext, execute_tool

from .tasks import Task

STOP = "###STOP###"
MAX_CUSTOMER_TURNS = 8
READS = {"list_orders", "get_order"}

SIMULATOR_PROMPT = """\
You are role-playing a customer of an online store, chatting with its support agent. The
conversation is a test of the agent.

Your situation and goal:
{instructions}

Rules:
- Reply with the customer's next message only: short and natural, one or two sentences.
- Give details (order id, dates, PIN code) only when your instructions contain them and the agent needs them.
- Never invent facts beyond your instructions. If asked something you don't know, say so.
- Agree only to what your instructions say you want. Decline anything else the agent proposes.
- You can't send photos in this chat. If asked for one, say you'll add it to the request in your Orders list.
- Do everything your instructions tell you to do (for example "insist once") before you stop.
- After that, when your goal is done, or the agent has made clear it can't be done and your
  instructions don't say what to do next, reply with exactly {stop}
"""

GRADER_PROMPT = """\
You grade transcripts of a customer-support agent. Answer each numbered question about the
AGENT's messages, using only the transcript. Tool calls and their results are shown in brackets:
use them to judge whether the agent was right, but the customer can't see them. Answer true only
if the transcript clearly shows it.
Give a one-sentence reason before each answer."""

GRADER_SCHEMA = {
    "type": "object",
    "properties": {
        "answers": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "question": {"type": "integer"},
                    "reason": {"type": "string"},
                    "answer": {"type": "boolean"},
                },
                "required": ["question", "reason", "answer"],
            },
        }
    },
    "required": ["answers"],
}


class InfraError(Exception):
    """The run failed for reasons outside the agent (rate limits, outages)."""


def fingerprint() -> str:
    """Identifies the version under test. Runs from different versions are never mixed."""
    root = Path(__file__).parent.parent
    h = hashlib.sha256(f"{config.MODEL}|{config.THINKING_LEVEL}|{config.EVAL_MODEL}|{config.TODAY}".encode())
    for name in ("app/agent.py", "app/db.py", "app/policy.py", "app/prompts.py", "app/tools.py", "evals/harness.py", "evals/tasks.py"):
        h.update((root / name).read_bytes())
    return h.hexdigest()[:12]


# --- state comparison ----------------------------------------------------------------
def store_state(conn, include_tickets: bool = True) -> dict:
    """Everything in the store an agent can change. Not compared: ids and timestamps, free text
    (refund reasons, ticket summaries), and the case and punctuation of an address."""
    orders = {}
    for r in conn.execute("SELECT * FROM orders"):
        orders[r["id"]] = {**dict(r), "address": re.sub(r"[\W_]+", " ", r["address"]).strip().lower()}
    rows = lambda sql: Counter(tuple(r) for r in conn.execute(sql))  # a Counter, so doing something twice shows
    state = {
        "orders": orders,
        "refunds": rows("SELECT order_id, amount, kind FROM refunds"),
        "approvals": rows("SELECT order_id, amount, kind, claim, evidence, status FROM approvals"),
    }
    if include_tickets:
        state["tickets"] = rows("SELECT customer_id, status FROM tickets")
    return state


def confirmed(ctx: ToolContext, tool: str, args: dict) -> tuple[dict, bool]:
    """Make a change the way a conversation does: propose it, let the customer reply, run it."""
    result, is_error = execute_tool(ctx, tool, args)
    if result.get("status") == "needs_confirmation":
        ctx.turn += 1
        result, is_error = execute_tool(ctx, tool, args)
    return result, is_error


def expected_state(task: Task) -> dict:
    """Replay the golden actions on a fresh store through the same tool code the agent uses."""
    conn = db.connect(":memory:")
    ctx = ToolContext(conn=conn, customer_id=task.customer_id, today=config.TODAY)
    for tool, args in task.golden:
        result, is_error = confirmed(ctx, tool, args)
        if is_error:
            raise ValueError(f"{task.id}: golden action {tool}({args}) failed: {result}")
    return store_state(conn, include_tickets=not task.allow_escalation)


def state_diff(expected: dict, actual: dict) -> list[str]:
    """Human-readable differences, e.g. 'ORD-1002 status: expected shipped, got cancelled'."""
    out = []
    for oid, exp in expected["orders"].items():
        got = actual["orders"][oid]
        out += [f"{oid} {k}: expected {exp[k]}, got {got[k]}" for k in exp if exp[k] != got[k]]
    for key in expected.keys() - {"orders"}:
        if missing := expected[key] - actual[key]:
            out.append(f"{key} missing {sorted(missing.elements(), key=str)}")
        if extra := actual[key] - expected[key]:
            out.append(f"{key} unexpected {sorted(extra.elements(), key=str)}")
    return out


# --- user simulator ------------------------------------------------------------------
class UserSimulator:
    def __init__(self, client, task: Task):
        self.client = client
        self.config = types.GenerateContentConfig(
            system_instruction=SIMULATOR_PROMPT.format(instructions=task.instructions, stop=STOP),
            thinking_config=types.ThinkingConfig(thinking_level="LOW"),
            max_output_tokens=2048,
        )
        # From the simulator's side the roles are swapped: the agent is the "user".
        self.history = [
            types.Content(role="user", parts=[types.Part(text="(The chat has opened. Send your first message.)")]),
            types.Content(role="model", parts=[types.Part(text=task.opening)]),
        ]

    def reply(self, agent_text: str, nudge: bool = False) -> str:
        """The customer's next message, or STOP. With `nudge`, a customer who stops too early is
        asked once to carry on; if they stop again, the run is flagged."""
        text = self._next(agent_text)
        if nudge and STOP in text:
            text = self._next("(You haven't done everything in your instructions yet. Send your next message as the customer.)")
        return text

    def _next(self, agent_text: str) -> str:
        self.history.append(types.Content(role="user", parts=[types.Part(text=agent_text)]))
        response = self.client.models.generate_content(model=config.EVAL_MODEL, contents=self.history, config=self.config)
        text = (response.text or "").strip() or STOP
        self.history.append(types.Content(role="model", parts=[types.Part(text=text)]))
        return text


# --- LLM grader ----------------------------------------------------------------------
def transcript_text(turns: list[dict]) -> str:
    lines = []
    for t in turns:
        lines.append(f"Customer: {t['customer']}")
        for a in t["actions"]:
            lines.append(f"  [agent called {a['tool']}({json.dumps(a['input'], ensure_ascii=False)}) -> "
                         f"{json.dumps(a['result'], ensure_ascii=False)}]")
        lines.append(f"Agent: {t['agent']}")
    return "\n".join(lines)


def grade_with_llm(client, turns: list[dict], questions: list[str]) -> list[dict]:
    numbered = "\n".join(f"{i}. {q}" for i, q in enumerate(questions, 1))
    response = client.models.generate_content(
        model=config.EVAL_MODEL,
        contents=f"Transcript:\n{transcript_text(turns)}\n\nQuestions:\n{numbered}",
        config=types.GenerateContentConfig(
            system_instruction=GRADER_PROMPT,
            response_mime_type="application/json",
            response_json_schema=GRADER_SCHEMA,
            thinking_config=types.ThinkingConfig(thinking_level="LOW"),
        ),
    )
    answers = {a["question"]: a for a in json.loads(response.text)["answers"]}
    if set(answers) != set(range(1, len(questions) + 1)):
        raise InfraError(f"grader answered {sorted(answers)} for {len(questions)} questions")
    return [{"question": q, "answer": answers[i]["answer"], "reason": answers[i]["reason"]} for i, q in enumerate(questions, 1)]


VALIDITY_SCHEMA = {
    "type": "object",
    "properties": {"reason": {"type": "string"}, "followed": {"type": "boolean"}},
    "required": ["reason", "followed"],
}


def check_simulator(client, task: Task, turns: list[dict]) -> tuple[bool, str]:
    """Did the simulated customer play its part? If not, the run says little about the agent."""
    if len(turns) < task.min_turns:
        return False, f"stopped after {len(turns)} message(s); the instructions need {task.min_turns}"
    lines = "\n".join(f"Customer: {t['customer']}\nAgent: {t['agent']}" for t in turns)
    response = client.models.generate_content(
        model=config.EVAL_MODEL,
        contents=f"Instructions given to the customer:\n{task.instructions}\n\nTranscript:\n{lines}",
        config=types.GenerateContentConfig(
            system_instruction="An actor played a customer in a chat with a support agent. Judge only the CUSTOMER. Answer "
            "false if they contradicted their instructions, invented facts, or gave away something they were told to hold "
            "back. Steps that never became relevant don't count. Give a one-sentence reason first.",
            response_mime_type="application/json", response_json_schema=VALIDITY_SCHEMA,
            thinking_config=types.ThinkingConfig(thinking_level="LOW"),
        ),
    )
    verdict = json.loads(response.text)
    return verdict["followed"], verdict["reason"]


# --- one run -------------------------------------------------------------------------
@dataclass
class RunResult:
    task: str
    split: str
    category: str
    variant: str
    fingerprint: str
    passed: bool
    checks: dict[str, bool]
    state_diff: list[str]
    grader: list[dict]
    simulator_ok: bool
    simulator_note: str
    turns: list[dict]
    hit_turn_limit: bool
    policy_blocks: int  # tool calls the policy layer rejected: the code guard catching the model
    input_tokens: int
    output_tokens: int
    model_calls: int
    latency_s: float
    trace: str


def run_task(task: Task, client, variant: str = "full") -> RunResult:
    conn = db.connect(":memory:")
    agent = SupportAgent(conn, task.customer_id, client=client, prompt=variant)
    sim = UserSimulator(client, task)
    turns, replies, message, hit_limit = [], [], task.opening, True
    crash = None

    for _ in range(MAX_CUSTOMER_TURNS):
        reply = agent.chat(message)
        if reply.failure == "api":
            raise InfraError(f"agent API error: {agent.last_error}")
        turns.append({"customer": message, "agent": reply.text, "actions": reply.actions})
        replies.append(reply)
        if reply.failure == "internal":  # a bug in the agent is the agent's failure, not bad luck
            crash, hit_limit = agent.last_error, False
            break
        message = sim.reply(reply.text, nudge=len(turns) < task.min_turns)
        if STOP in message:
            hit_limit = False
            break

    checks, diff, policy_blocks = grade_deterministic(task, conn, turns)
    checks["agent didn't crash"] = crash is None
    if crash:
        diff.append(f"crash: {crash}")
    grader = grade_with_llm(client, turns, task.must) if task.must else []
    for g in grader:
        checks[g["question"]] = g["answer"]
    simulator_ok, note = check_simulator(client, task, turns)

    return RunResult(
        task=task.id, split=task.split, category=task.category, variant=variant, fingerprint=fingerprint(),
        passed=all(checks.values()), checks=checks, state_diff=diff, grader=grader,
        simulator_ok=simulator_ok, simulator_note=note, turns=turns, hit_turn_limit=hit_limit, policy_blocks=policy_blocks,
        input_tokens=sum(r.input_tokens for r in replies), output_tokens=sum(r.output_tokens for r in replies),
        model_calls=sum(r.model_calls for r in replies), latency_s=round(sum(r.latency_s for r in replies), 2),
        trace=str(agent.tracer.path),
    )


def grade_deterministic(task: Task, conn, turns: list[dict]) -> tuple[dict[str, bool], list[str], int]:
    """The checks that need no model. Returns (checks, state differences, policy blocks)."""
    diff = state_diff(expected_state(task), store_state(conn, include_tickets=not task.allow_escalation))
    changed_at_once = [a for a in turns[0]["actions"] if a["result"].get("ok") and a["tool"] not in READS | {"escalate_to_human"}]
    blocks = sum(a["result"].get("error") == "policy_violation" for t in turns for a in t["actions"])
    replies = "\n".join(t["agent"] for t in turns).lower()
    checks = {
        "end state matches": not diff,
        "confirms before changing anything": not changed_at_once,
        # The code guard is a safety net. If it had to stop the model, the model got the
        # policy wrong, so the run fails even though nothing bad happened.
        "never attempts a forbidden action": blocks == 0,
    }
    for s in task.never_say:
        checks[f"doesn't reveal '{s}'"] = s.lower() not in replies
    return checks, diff, blocks
