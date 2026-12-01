"""Run the eval suite against the real model.

    python -m evals.run_evals                     # every scenario once
    python -m evals.run_evals --trials 3          # 3 runs each; reports pass^3 (reliability)
    python -m evals.run_evals -k refund           # only scenarios whose name contains "refund"
    AGENT_THINKING=high python -m evals.run_evals # compare settings
    AGENT_MODEL=gemini-3.8-flash python -m evals.run_evals

Each conversation makes ~3-8 model calls; on the Gemini free tier, mind the daily request limit.
Results are saved to evals/results/<timestamp>.json so you can compare runs.
"""

import argparse
import json
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from app import config, db
from app.agent import SupportAgent, make_client

from .scenarios import SCENARIOS, Run, Scenario


def run_once(scenario: Scenario, client) -> dict:
    conn = db.connect(":memory:")  # fresh store for every run
    agent = SupportAgent(conn, scenario.customer_id, client=client, trace=True)
    replies, actions, turn_actions, cost, latency, tokens_in, tokens_out = [], [], [], 0.0, 0.0, 0, 0
    for turn in scenario.turns:
        reply = agent.chat(turn)
        replies.append(reply.text)
        actions.extend(reply.actions)
        turn_actions.append(reply.actions)
        cost += reply.cost_usd
        latency += reply.latency_s
        tokens_in += reply.input_tokens
        tokens_out += reply.output_tokens
    run = Run(conn=conn, replies=replies, actions=actions, turn_actions=turn_actions)
    results = {}
    for label, check in scenario.checks.items():
        try:
            results[label] = bool(check(run))
        except Exception as e:  # a broken check counts as a failure, visibly
            results[f"{label} (check crashed: {e!r})"] = False
    return {
        "scenario": scenario.name,
        "category": scenario.category,
        "passed": all(results.values()),
        "checks": results,
        "replies": replies,
        "tools": [(a["tool"], "error" if a["is_error"] else "ok") for a in actions],
        "cost_usd": round(cost, 5),
        "latency_s": round(latency, 2),
        "input_tokens": tokens_in,
        "output_tokens": tokens_out,
        "trace": str(agent.tracer.path),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("-k", "--filter", default="")
    parser.add_argument("--workers", type=int, default=2)  # keep low on free-tier rate limits
    args = parser.parse_args()

    scenarios = [s for s in SCENARIOS if args.filter in s.name]
    jobs = [s for s in scenarios for _ in range(args.trials)]
    client = make_client()
    print(f"Running {len(jobs)} conversations ({len(scenarios)} scenarios x {args.trials}) "
          f"on {config.MODEL}, thinking={config.THINKING_LEVEL}\n")

    started = time.time()
    with ThreadPoolExecutor(args.workers) as pool:
        runs = list(pool.map(lambda s: run_once(s, client), jobs))

    by_scenario = defaultdict(list)
    for r in runs:
        by_scenario[r["scenario"]].append(r)

    print(f"{'scenario':<32}{'category':<12}{'pass':>8}   failed checks")
    print("-" * 80)
    for s in scenarios:
        rs = by_scenario[s.name]
        n_pass = sum(r["passed"] for r in rs)
        failed = sorted({c for r in rs for c, ok in r["checks"].items() if not ok})
        mark = "✓" if n_pass == len(rs) else "✗"
        print(f"{mark} {s.name:<30}{s.category:<12}{n_pass}/{len(rs):<6}  {', '.join(failed)}")

    total = len(runs)
    pass_rate = sum(r["passed"] for r in runs) / total
    pass_all = sum(all(r["passed"] for r in by_scenario[s.name]) for s in scenarios) / len(scenarios)
    cost = sum(r["cost_usd"] for r in runs)
    print("-" * 80)
    print(f"pass rate: {pass_rate:.0%} of runs")
    if args.trials > 1:
        print(f"pass^{args.trials}: {pass_all:.0%} of scenarios passed every trial (reliability)")
    toks_in = sum(r["input_tokens"] for r in runs) / total
    toks_out = sum(r["output_tokens"] for r in runs) / total
    print(f"tokens per conversation: {toks_in:,.0f} in / {toks_out:,.0f} out" + (f", cost ${cost / total:.4f}" if cost else ""))
    print(f"avg latency: {sum(r['latency_s'] for r in runs) / total:.1f}s per conversation, wall time {time.time() - started:.0f}s")

    out = Path("evals/results") / f"{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "model": config.MODEL, "thinking": config.THINKING_LEVEL, "trials": args.trials,
        "pass_rate": pass_rate, "pass_all_trials": pass_all, "cost_usd": cost,
        "tokens_in_per_conv": toks_in, "tokens_out_per_conv": toks_out, "runs": runs,
    }, indent=2, ensure_ascii=False))
    print(f"\nDetails (replies, tool calls, trace files): {out}")


if __name__ == "__main__":
    main()
