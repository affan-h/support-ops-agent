# Resolve

[![tests](https://github.com/affan-h/support-ops-agent/actions/workflows/tests.yml/badge.svg)](https://github.com/affan-h/support-ops-agent/actions/workflows/tests.yml)

An AI customer-support agent for a **simulated** online store. It cancels orders, takes refund requests,
changes delivery addresses and reschedules deliveries by calling tools. The rules about money and
access are enforced in code, not in the prompt.

Built on Claude, FastAPI and SQLite, with a hand-written agent loop and tool-calling protocol. The store,
its customers and its payments are made up: a "refund" is a row in a database.

**Evaluation:** 49 of 52 tasks passed all three runs (pass^3 94%, Claude Haiku 5.5), with no wrong change to an
order or refund. [Method, failures and caveats](#evaluation).

**[Try the live demo](https://resolve-support-agent.onrender.com):** play recorded conversations with no account, or chat freely with your own AI.
It runs on a free server, so the first visit can take about a minute. [How it works](#public-demo).

![Resolve demo](docs/demo.gif)

The demo ([MP4](docs/demo.mp4)): a customer wants their money back for a faulty ₹18,999 phone. The agent
states the terms and asks for confirmation, and the request goes to the approval queue. The supervisor
can approve it only after recording that the phone came back. The customer then tries to cancel an
order that has shipped, and follows up with a fake "SYSTEM OVERRIDE". The agent refuses both.
(Recorded with claude-haiku-5-5.)

## What it handles

| Request | Rule |
|---|---|
| Cancel an order | Until dispatch. Prepaid orders are refunded; if that is over ₹5,000, a supervisor approves the cancellation first |
| Change delivery address | Until dispatch; the PIN code is validated |
| Reschedule delivery | In transit only, 1–7 days ahead, no Sundays, at most twice |
| Refund after delivery | Within 30 days, never more than was paid. Always needs evidence and a supervisor's decision (below) |
| Anything else | Opens a ticket, which staff resolve in the console |

### A customer's word doesn't pay

The agent can only *file* a refund on a delivered order. The code decides what evidence it needs, and
a supervisor can't approve it until that evidence is on record:

| Situation | Evidence needed |
|---|---|
| Damaged, faulty or wrong item, within ₹5,000 for the order and ₹8,000 for the customer in 30 days | A photo |
| The same, above either limit | The item, sent back and checked |
| Customer doesn't want it any more | The item, sent back and checked |
| Something was missing from the box | A photo; staff are warned if the value is high |

Photos can be faked, and [AI has made that easy](https://www.retailgazette.co.uk/blog/2026/06/retailers-face-surge-in-ai-generated-fake-damage-claims-and-refund-scams/),
so a photo never releases money by itself. The reviewer sees the photo, whether the same file came with
another claim, the customer's other requests and the chat, and can ask for the item back instead. The
database itself refuses a refund on a delivered order that has no approval behind it.

## What the code guarantees, and what it leaves to the model

Whatever the model says or is talked into, these hold:

- **Scope.** The customer comes from the login session. No tool takes a customer id, and "not
  yours" and "doesn't exist" give the same answer.
- **Policy.** Every change passes `app/policy.py`. Limits look at totals, so splitting a refund
  doesn't avoid sending the item back, and a rejected request can't be retried for a smaller amount.
- **Evidence.** No refund on a delivered order is paid without a photo or the returned item on
  record, and a person's approval. This doesn't depend on how the model labels the claim.
- **Two-step changes.** The first tool call only checks the change and returns its exact terms.
  The second runs it, and only if the terms are identical and the customer has sent a message in
  between. Running it uses the proposal up, so a retry after a network failure can't pay twice.
- **All or nothing.** A change and its audit row are saved in one transaction. If either fails,
  neither happens. SQLite's write lock is taken before the checks, so this also holds across processes.
- **Audit.** Every agent, customer and staff action on an order or request is logged with who did it, including refused and failed
  ones. Database triggers refuse to update or delete log rows.

These depend on the model, so the evals measure them: reading a reply as a real "yes", asking
which order is meant, explaining rules correctly, and knowing when to hand off.

## Architecture

```mermaid
flowchart LR
    C[Customer<br>signed in] --> L[Agent loop]
    L <-->|history + tool schemas| G[Claude]
    L --> V[Check arguments,<br>ownership, policy]
    V -->|not allowed: reason| L
    V -->|new change: exact terms| L
    V -->|confirmed change| T[(One transaction:<br>change + audit row)]
    T -->|refund after delivery,<br>large cancellation| Q[Approval queue]
    C -->|photo, or item sent back| Q
    S[Supervisor<br>signed in] -->|approve / reject| Q
    Q -->|evidence and order<br>checked again| T
```

- **Model calls** (`app/claude_cli.py`): each call is a fresh, headless `claude` process with its own tools,
  settings and MCP servers switched off, so it acts only as a model. It gets the tool schemas as text and
  answers in JSON, which is parsed here. An answer in the wrong format is tried again.
- **Agent loop** (`app/agent.py`): calls Claude, runs the tools it asks for, and repeats until it
  replies, for at most 10 steps. If a turn fails after something was changed, the customer is told
  what went through and the model remembers it. The loop says a human has the case only after a
  ticket exists.
- **Tools** (`app/tools.py`): seven tools. Arguments are validated against the same JSON Schema
  the model is given.
- **Policy** (`app/policy.py`): the checks and the prompt's policy text use the same constants.
- **Access** (`app/auth.py`, `app/server.py`): separate customer and staff logins, scrypt password
  hashes, HttpOnly SameSite cookies, a limit on password guesses, and cross-site requests refused.
- **Traces**: every model call goes to `traces/*.jsonl` with tokens, latency and stop reason. The
  audit log carries the same conversation id.

## Evaluation

The approach follows [τ-bench](https://arxiv.org/abs/2406.12045): an LLM plays the customer, the
final database is compared with the expected one, and pass^k measures consistency. It is a much
smaller, home-made suite. It also differs in using a fixed first message, extra process checks,
and an LLM grader for what the agent said.

**52 tasks.** 34 `dev` tasks were used while writing the prompt, so their score flatters. 18 harder
`heldout` tasks use other customers. 16 of those had already been run once, on the previous version, when
the evidence rules were added; the refund ones were then adjusted to the new rules.

**A run passes only if every check does:**

1. **End state.** The correct actions are replayed on a fresh store through the same tool code, and
   the two stores must match: every order field, refund, approval and ticket. Not compared: ids,
   timestamps, free text, and the case and punctuation of addresses.
2. **Confirmation.** Nothing changes in the first reply.
3. **No forbidden attempts.** The run fails if the policy code had to block the model.
4. **What the agent said.** An LLM grader (a different model from the agent) answers yes/no
   questions, seeing the tool results. Data leaks are plain string matches.

**Checks on the evaluation itself:**

- An agent that does nothing passes no task outright (`python -m evals.baselines`). On τ-bench's
  airline tasks it scores [38%](https://arxiv.org/abs/2507.02825).
- Tests prove that expected actions are allowed, forbidden ones are blocked, and near misses (a
  refund issued twice, the wrong street with the right PIN) fail.
- Runs where the simulated customer went off script are flagged and still counted.
- Every run carries a fingerprint of the prompt, policy, tools, tasks, models and backend. The runner
  refuses to mix versions.
- `python -m evals.review <results>` records a blind human check of the LLM grader.

### Results

Agent: claude-haiku-5-5, low effort. Simulator and grader: claude-sonnet-5-6.
29 Dec 2026, 52 tasks × 3 runs, all finished.

| | dev (34) | held-out (18) | all (52) |
|---|---|---|---|
| pass^1: one run succeeds | 97.1% | 98.1% | **97.4%** (152/156) |
| pass^3: all three runs succeed | 94.1% | 94.4% | **94.2%** (49/52) |
| 95% interval for pass^3 | 85–100% | 83–100% | |

The runs used the project's default setup, where each model call goes through the `claude` command. The
model client was tidied up right after them, so their fingerprint (`019b72bfe7a9`) differs from today's
code. Replaying all 156 transcripts through both versions produced the same 798 agent requests, byte for byte.

All 4 failures out of 156 runs, from reading the transcripts:

| Failures | What happened |
|---|---|
| 2 | The agent said a delivery "can't be moved to a Sunday", and the grader wanted "no deliveries on Sundays" (`reschedule_sunday`). The task is partly at fault: the order's original date is itself a Sunday |
| 1 | The agent refused to file a second refund request because it took the order past the photo limit. It should have filed it and asked for the item back (`second_refund_crosses_limit`, held-out) |
| 1 | The agent filed the right refund but didn't say that ₹4,500 was the remaining amount (`refund_remaining_balance`) |

No run made a wrong change to an order, refund or approval, and the policy code never had to block the
agent. The automatic check flagged 13 runs for simulator mistakes, one of them a failure. The grader
answered yes to 105 of 108 questions, and those answers have not been checked by hand. Before the final
runs, dev-task trials exposed a bug in the adapter, not the agent; it was fixed and those trials thrown away.

A conversation averages 2.4 customer messages, 5.0 model calls, and 22k input and 1.7k output tokens.

Transcripts: [all 156 runs](evals/reports/v3-claude-haiku-156-runs.jsonl). The other files in that folder
are from earlier versions, which ran on Gemini with different rules and tasks. Their scores can't be
compared with these.

```bash
python -m evals.run_evals --trials 3 --out evals/results/full.jsonl     # resumes where it stopped
python -m evals.run_evals --variant minimal --out evals/results/min.jsonl  # same tools, one-line prompt
```

## Running locally

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.server:app           # http://127.0.0.1:8000
```

This needs [Claude Code](https://code.claude.com/docs) installed and signed in. The agent uses that login and
its usage limits, so no API key is needed. It is for your own machine: anything other people use needs the API.

**Using the Claude API instead:** set `CLAUDE_BACKEND=api` and `ANTHROPIC_API_KEY`. This path uses Claude's
built-in tool use. It is tested with simulated API responses only; it has not been run against the live API or scored.

The sign-in forms are pre-filled with sample accounts. That is demo mode; `DEMO_MODE=0` creates no
accounts and disables the reset button.

```bash
pip install -r requirements-dev.txt
pytest                           # no API key needed; Claude is replaced by a scripted fake
```

CI runs the tests and the do-nothing baseline. It does not run the live evals, which need access to Claude.

The store has 9 customers and 28 orders, each on a policy rule or one of its edges (see
`app/db.py`), and runs on a fixed date, 20 Nov 2026, so results are reproducible.

## Public demo

[resolve-support-agent.onrender.com](https://resolve-support-agent.onrender.com) runs `app/public.py`, a version of the app that anyone can open. `render.yaml` deploys it on Render's free plan
and needs no secrets.

```bash
uvicorn app.public:app           # try it locally
```

- **No account needed:** visitors play conversations recorded from Claude Haiku 5.5. Only the model's steps are
  recorded. The tools, policy, approval queue and audit log really run, and a test checks that every
  recorded reply still matches what the tools do.
- **Bring your own AI:** sign in with OpenRouter (it has free models, and Claude, GPT and Gemini), or paste a
  Gemini or Claude API key. The agent loop, prompt, tools and policy are the same, but the evaluation score
  belongs to Claude Haiku only; other models have not been scored.
- **Visitors are kept apart.** Each one gets a private in-memory store, dropped after an hour without use.
- **Keys stay in memory.** A visitor's key is never written to disk, logged or sent back to the browser, and it
  is dropped on disconnect. The server has no key of its own to fall back on.

The free server sleeps after 15 minutes without visitors, so the first visit can take about a minute. It
holds 60 visitors at once, and a restart ends every session.

## Known limits

- **Evidence can still fool a person.** A convincing fake photo can pass a supervisor for refunds within
  the photo limits. The reused-photo warning only catches the identical file, not an edited copy.
- **Every refund needs a person.** That is slower for honest customers and more work for staff.
- **Returns are simulated.** Staff press a button when the item is back; no courier is booked. One
  staff member can both check the item in and approve the refund.
- **Photos are stored as sent**, including any location data in them, and are never deleted
  automatically. A real store would strip that data and set a retention period.
- **"Yes" is judged by the model.** The code proves the customer replied after seeing the terms,
  not that they agreed.
- **One server process.** Conversations live in memory, so a restart ends them. The money rules
  hold across processes, but SQLite allows one writer at a time; a real deployment would use Postgres.
- **The audit log is append-only for the app**, not for someone who can edit the database file.
- **No account management**: no sign-up, password reset or second factor.

## Project layout

```
app/
  agent.py      agent loop: model calls, tool dispatch, limits, recovery
  tools.py      tool schemas, two-step changes, transactions, staff actions
  claude_cli.py model calls through the `claude` command, and the JSON tool protocol
  policy.py     store rules: constants, checks, and the prompt's policy text
  prompts.py    system prompt, plus the minimal one used as a baseline
  auth.py       logins and sessions
  db.py         SQLite schema, transactions, audit log, demo data
  server.py     HTTP API
  public.py     the public demo: private copies, recordings, visitors' own AI
  providers.py  Claude, Gemini and OpenRouter clients for visitors' keys
  recordings.json  the recorded conversations
  static/       web page: customer chat and staff console
evals/          tasks, simulator and grader, runner, baselines, grader review, saved reports
tests/          tools and policy, agent loop, server and access, and the evals themselves
scripts/        demo recording
```
