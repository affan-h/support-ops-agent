"""Chat with the agent in your terminal.

    python cli.py              # pick a customer interactively
    python cli.py C001         # log in as Priya
"""

import json
import sys

from app import config, db
from app.agent import SupportAgent

DIM, GREEN, RED, RESET = "\033[2m", "\033[32m", "\033[31m", "\033[0m"


def main() -> None:
    conn = db.connect(config.DB_PATH)
    customers = conn.execute("SELECT id, name FROM customers").fetchall()
    customer_id = sys.argv[1] if len(sys.argv) > 1 else None
    if customer_id is None:
        for c in customers:
            print(f"  {c['id']}  {c['name']}")
        customer_id = input("Log in as customer id: ").strip().upper()

    agent = SupportAgent(conn, customer_id)
    print(f"{DIM}Simulated date {config.TODAY}. Trace: {agent.tracer.path}. Commands: /orders, /reset, /quit{RESET}\n")

    while True:
        try:
            text = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not text:
            continue
        if text == "/quit":
            break
        if text == "/reset":
            db.reset(conn)
            agent = SupportAgent(conn, customer_id)
            print(f"{DIM}Store reset, new conversation.{RESET}")
            continue
        if text == "/orders":
            for o in db.snapshot(conn, customer_id)["orders"]:
                print(f"  {o['id']}  {o['status']:<17} ₹{o['total']:>9,.0f}  {o['items'][0]['name']}")
            continue

        reply = agent.chat(text)
        for a in reply.actions:
            color = RED if a["is_error"] else GREEN
            print(f"{DIM}  ↳ {a['tool']}({json.dumps(a['input'], ensure_ascii=False)}) → {color}"
                  f"{json.dumps(a['result'], ensure_ascii=False)[:160]}{RESET}")
        print(f"\naria> {reply.text}")
        print(f"{DIM}  [{reply.model_calls} model calls · {reply.latency_s}s · "
              f"{reply.input_tokens:,} in / {reply.output_tokens:,} out tokens]{RESET}\n")


if __name__ == "__main__":
    main()
