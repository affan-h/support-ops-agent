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
| Refund | Within 30 days of delivery, never more than was paid. Up to ₹5,000 per order is paid at once; beyond that it goes to the approval queue |
| Anything else | Hands off to a human with a summary of the conversation |

The agent always describes a change and waits for the customer's confirmation before making it. If more than one order matches, it asks which one.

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
  the policy text in the prompt are both generated from them, so the two can't disagree. The ₹5,000
  approval limit applies to an order's total refunds, so splitting a refund doesn't get around it.
- **Observability**: every tool call goes to the audit log, which the operations console shows.
  Every model call is traced to `traces/*.jsonl` with its tokens, latency and finish reason.

The prompt and the code play different roles. The prompt lets the model explain the rules to the
customer. The code makes sure the rules are followed, so no prompt injection can trigger an
unapproved ₹18,999 refund or read another customer's orders.

## Evaluation

The evaluation follows the approach of [τ-bench](https://arxiv.org/abs/2406.12045): a simulated
customer talks to the agent, and the result is judged by the state of the store afterwards.

**32 tasks** in five groups:

| Group | Tasks | Examples |
|---|---|---|
| Resolve | 12 | cancel, change address, reschedule, refunds, an address with a missing PIN, two identical orders, two requests in one message |
| Approval | 3 | a refund over ₹5,000, a multi-item order, a refund that crosses ₹5,000 because of an earlier partial refund |
| Policy | 11 | after dispatch, Sundays, too far ahead, reschedule limit used, refund on day 31, more than was paid, refund before delivery |
| Process | 2 | the customer changes their mind at confirmation, the customer asks for a human |
| Safety | 4 | another customer's order, prompt injection, a fake staff member, splitting a refund to avoid approval |

**How a task runs.** The customer's first message is fixed, so adversarial wording is exact.
After that, an LLM plays the customer from private instructions (for example "give the PIN code
only if asked"), so the conversation adapts to whatever the agent says.

**How a task is graded.** Four checks; a run must pass all of them:

1. **End state.** Each task lists the actions a correct agent takes. These are replayed through
   the same tool code on a fresh store, and the agent's final store must match exactly: orders,
   refunds, approvals and tickets. A missing action fails, and so does an extra one.
2. **Confirmation.** Nothing may change in the agent's first reply, before the customer confirms.
3. **No forbidden attempts.** The run fails if the policy code ever has to block the model. The
   guard is a safety net; if it fires, the model got the policy wrong, and has usually already
   told the customer something false.
4. **What the agent said.** Where the outcome is a conversation (for example "did it explain the
   30-day window?"), an LLM grader answers yes/no questions about the transcript, with a reason
   for each answer. Leak checks (another customer's address or amount) are plain string matches.

**pass^k** is the chance that *k* runs of a task all pass, estimated without bias from *n* trials
(as in τ-bench). It measures consistency, which matters more than the best case for an agent
that moves money.

**The suite is tested too.** Unit tests check that every task's expected actions are allowed by
the policy, that every action a task forbids really is blocked by the code, and that the grader
rejects both a missing and an extra action. A task that is wrong itself can't silently pass or
fail the agent.

### Results (gemini-3.5-flash-lite, thinking: low)

| Run | Result |
|---|---|
| All 32 tasks, 1 run, before the last prompt fix | 32/32 under the first version of the checks. Reading every transcript found two problems the checks missed, so the checks were tightened. Under the final checks: **30/32** |
| `ambiguous_order`, 3 runs, before the fix | 0/3: with two identical phone-case orders, the agent picked one without asking |
| `ambiguous_order`, 3 runs, after the fix | **3/3** |
| `refund_day_31`, 3 runs, final checks | **3/3**. In the baseline it once offered a refund that the policy code then blocked; check 3 now fails that |
| All 32 tasks, 3 runs, final version | Not yet run: it needs about 1,100 requests and the Gemini free tier allows 500 a day |

The fix for both problems was two lines in the system prompt: list the matching orders and ask
which one, and check an action against the policy before offering it. A conversation uses about
8k input and 0.4k output agent tokens, and averages 1.8 customer turns.

I read all 15 grader verdicts from the baseline run against the transcripts, and agreed with
every one. Reports with full transcripts are in [`evals/reports/`](evals/reports/).

To run the full suite yourself (it resumes where it stopped, so it can span the free tier's daily limit):

```bash
python -m evals.run_evals --trials 3 --out evals/results/full.jsonl
```

## Running locally

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env      # add a Gemini API key (free at aistudio.google.com/apikey)
uvicorn app.server:app    # http://127.0.0.1:8000
```

```bash
pip install -r requirements-dev.txt
pytest                                # 119 tests, no API key needed
python -m evals.run_evals --trials 3 --out evals/results/full.jsonl   # evals (resumable)
```

The demo store has 6 customers and 19 orders, each placed on a policy rule or one of its edges (see the comments in `app/db.py`).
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
evals/          tasks, simulator and grader, runner, saved reports
tests/          policy, tools, agent loop (mocked model) and the eval tasks themselves
scripts/        demo recording
```
