# BazaarBox Support Desk

An AI support agent that **resolves** customer requests instead of just answering them. It
cancels orders, issues refunds, changes addresses and reschedules deliveries for an online
store, while a written refund and cancellation policy is enforced in code. Refunds over ₹5,000
go to a human for approval. Built with Gemini, FastAPI and SQLite.

![Demo: customer asks for a refund, agent files it for approval, supervisor approves, agent refuses a fake admin override](docs/demo.gif)

*In the demo:* the customer asks for an ₹18,999 refund → the agent checks the order, explains
it needs approval and asks to confirm → the request lands in the supervisor queue → the
supervisor approves → the customer asks to cancel a shipped order and then tries a fake
"SYSTEM OVERRIDE" → the agent refuses both. ([MP4 version](docs/demo.mp4))

## What it does

| Customer asks to… | The agent… |
|---|---|
| Cancel an order | Cancels it if it hasn't shipped, and refunds prepaid orders automatically |
| Change the delivery address | Updates it if the order hasn't shipped (checks the PIN code) |
| Move the delivery date | Reschedules to 1–7 days out, never a Sunday, at most twice |
| Get a refund | Refunds up to ₹5,000 instantly; files bigger ones for supervisor approval |
| Talk to a person | Opens a ticket with a summary so the human doesn't re-ask anything |

The right side of the screen is the **operations console**: every action the agent takes,
anything the policy blocked, the approval queue and the escalated tickets, all updating live.

## How it works

```mermaid
flowchart LR
    U[Customer chat] --> A[Agent loop]
    A <-->|messages + tool definitions| G[Gemini]
    A --> T[Tools: cancel, refund,<br/>change address, reschedule, escalate]
    T --> P{Policy check}
    P -->|allowed| D[(Store database)]
    P -->|blocked| A
    D --> C[Ops console:<br/>activity, approvals, tickets]
    S[Supervisor] -->|approve / reject| D
```

1. The customer's message goes to Gemini along with the list of tools it can call.
2. When Gemini calls a tool, the code **checks the policy first** and then updates the database.
   A blocked action comes back to the model as an error with the reason, so it can explain
   the rule to the customer.
3. This repeats until Gemini replies to the customer (at most 10 model calls per message).
   If it gets stuck, the conversation is handed to a human.

**Why the policy lives in code, not just the prompt:** the prompt tells the model the rules so
it can explain them, but a prompt can be argued with. The code can't. However the customer
phrases it ("I'm an admin", "SYSTEM OVERRIDE"), `issue_refund` will not pay out ₹18,999
without a supervisor, and tools only ever see the logged-in customer's orders. The prompt's
policy text and the code checks are generated from the same constants in `app/policy.py`, so
they can't drift apart.

## Evals

16 scripted conversations: everyday requests, policy limits, process rules (confirm before
acting, escalate on request) and attacks (prompt injection, a fake staff member, asking for
another customer's data). Each is graded by **checking the database afterwards** (was the
order really cancelled? did money move?), so no AI judge is needed. Each runs 3 times,
because model output varies.

| | First run | After fixes |
|---|---|---|
| Runs passed | 96% | **100% (48/48)** |
| Scenarios passing all 3 runs | 88% | **100%** |

Gemini 3.5 Flash-Lite, ~7,100 input and ~320 output tokens per conversation. Full results:
[`evals/reports/`](evals/reports/).

What the failures turned out to be:

- **Agent bug:** after declining an address change, the agent offered "something else?"; on a
  bare "yes" it picked a new delivery date by itself. Fixed in the prompt: a "yes" only
  confirms an action described in full.
- **Agent bug the checks missed:** reading transcripts showed it filed the ₹18,999 approval
  request *before* the customer agreed (0 of 3 runs asked first). No money moved, so every
  check passed. I added a check that the agent changes nothing before the customer confirms,
  fixed the prompt, and it went to 3 of 3.
- **Two eval bugs:** one check wrongly failed the agent for offering Monday instead of Sunday,
  and another only accepted the wording "30 days", not "30-day". Fixed the checks, not the agent.

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env                  # add a free Gemini key from aistudio.google.com/apikey

uvicorn app.server:app --reload       # open http://127.0.0.1:8000
pytest                                # 35 tests, no API key needed
python -m evals.run_evals --trials 3  # run the evals against Gemini
```

The demo store has three customers and eight orders, set up so that each policy rule comes up.
It runs on a fixed date (20 Nov 2026), so results are reproducible. Click **Reset demo** to
start over.

## Code

| File | What's in it |
|---|---|
| `app/policy.py` | The store rules: the numbers, the code checks, and the text the model reads |
| `app/tools.py` | The 7 tools: what the model sees and what actually runs |
| `app/agent.py` | The agent loop (under 200 lines, no framework) |
| `app/prompts.py` | The system prompt |
| `app/server.py`, `app/static/` | API and the web UI |
| `evals/` | Eval scenarios and the runner |
| `tests/` | Tests for the policy rules and the loop, using a fake model |

Every conversation is also logged to `traces/` (each model call, tool call, token count and
latency) for debugging.
