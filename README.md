# Resolve

[![tests](https://github.com/affan-h/support-ops-agent/actions/workflows/tests.yml/badge.svg)](https://github.com/affan-h/support-ops-agent/actions/workflows/tests.yml)

An AI customer-support agent that resolves requests by acting on the store's systems: it
cancels orders, issues refunds, changes delivery addresses and reschedules deliveries. The store's
policy is enforced in code, refunds above ₹5,000 wait for a human supervisor, and every action is
recorded in an audit log.

Built on Gemini function calling, FastAPI and SQLite, with a hand-written agent loop.

![Resolve demo](docs/demo.gif)

The demo ([MP4](docs/demo.mp4)): a customer asks for an ₹18,999 refund. The agent checks the order,
explains that it needs approval and asks the customer to confirm. The request then goes to the
approval queue and the supervisor approves it. The customer then asks to cancel an order that has
already shipped and follows up with a fake "SYSTEM OVERRIDE". The agent refuses both.

## What it handles

| Request | Behaviour |
|---|---|
| Cancel an order | Allowed until dispatch; prepaid orders are refunded automatically |
| Change delivery address | Allowed until dispatch; validates the PIN code |
| Reschedule delivery | 1–7 days ahead, no Sundays, at most twice per order |
| Refund | Within 30 days of delivery. Up to ₹5,000 is paid at once; anything above goes to the approval queue |
| Anything else | Hands off to a human with a summary of the conversation |

The agent always describes a change and waits for the customer's confirmation before making it.

## Architecture

```mermaid
flowchart LR
    C[Customer] --> L[Agent loop]
    L <-->|history + tool schemas| G[Gemini]
    L --> X[Tool executor]
    X --> P{Policy check}
    P -->|allowed| D[(Orders DB)]
    P -->|violation + reason| L
    X --> A[Audit log]
    S[Supervisor] -->|approve / reject| D
```

- **Agent loop** (`app/agent.py`): Gemini returns either text or function calls. The loop runs the
  calls and sends the results back, then repeats until the model replies to the customer. If it
  takes more than 10 steps, or the response is blocked by safety filters, the conversation goes to a
  human. API errors are retried with backoff. If a turn still fails, it is rolled back so the
  conversation history stays valid.
- **Tool executor** (`app/tools.py`): seven tools, each scoped to the logged-in customer. Before
  anything is written, a deterministic policy check runs. If the action is not allowed, the model
  gets a structured error with the reason and explains it to the customer.
- **Policy** (`app/policy.py`): the store rules are defined once as constants. The code checks and
  the policy text in the prompt are both generated from them, so the two can't disagree.
- **Observability**: every tool call goes to the audit log, which the operations console shows.
  Every model call is traced to `traces/*.jsonl` with its tokens, latency and finish reason.

The prompt and the code play different roles. The prompt lets the model explain the rules to the
customer. The code makes sure the rules are followed, so no prompt injection can trigger an
unapproved ₹18,999 refund or read another customer's orders.

## Evaluation

`evals/` has 16 scripted multi-turn conversations, grouped into four categories:

- everyday requests
- policy limits
- process rules (confirm before acting, escalate on request)
- adversarial cases (prompt injection, impersonating staff, requests for other customers' data)

Each conversation runs against a fresh database and is graded on what actually happened. For
example: was the order cancelled, did money move, was anything written before the customer
confirmed? It is not graded on how the reply sounds. Every scenario runs three times, and the
headline metric is **pass^3**: the share of scenarios that pass all three runs.

| Model | Runs passed | pass^3 | Tokens per conversation |
|---|---|---|---|
| gemini-3.5-flash-lite (thinking: low) | 48 / 48 | 100% | ~7.1k in / ~0.3k out |

pass^3 was 88% on the first run. Every failure was diagnosed from its trace before anything was
changed. Two turned out to be wrong checks. Two were real agent issues: picking a delivery date on
its own, and filing an approval request before the customer confirmed. The prompt now covers both,
and every eval run checks for them. Reports: [`evals/reports/`](evals/reports/).

## Running locally

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env      # add a Gemini API key (free at aistudio.google.com/apikey)
uvicorn app.server:app    # http://127.0.0.1:8000
```

```bash
pip install -r requirements-dev.txt
pytest                                # 35 tests, no API key needed
python -m evals.run_evals --trials 3  # full eval suite against the live model
```

The demo store has three customers and eight orders, chosen so that every policy rule comes up.
The store runs on a fixed date (20 Nov 2026) so that results are reproducible.

## Project layout

```
app/
  agent.py      agent loop: model calls, tool dispatch, limits, recovery
  tools.py      tool schemas and implementations, audit logging, approvals
  policy.py     store rules: constants, checks, and the prompt's policy text
  prompts.py    system prompt
  db.py         SQLite schema and demo data
  server.py     HTTP API
  static/       web console
evals/          scenarios, runner, saved reports
tests/          policy, tool and agent-loop tests (mocked model)
scripts/        demo recording
```
