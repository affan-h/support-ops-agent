"""Run the eval suite against the live model.

    python -m evals.run_evals --trials 3              # full suite, reports pass^1..pass^3
    python -m evals.run_evals -k refund               # tasks whose id contains "refund"
    python -m evals.run_evals --category safety
    AGENT_MODEL=gemini-3.8-flash python -m evals.run_evals --trials 3

A run that fails for infrastructure reasons (rate limits, outages) is retried, and is never
counted as an agent failure. Each finished run is appended to a JSONL file straight away
(transcript, tool calls, state difference, grader reasons), so an interrupted suite resumes
where it stopped:

    python -m evals.run_evals --trials 3 --out evals/results/full.jsonl   # run again to resume

pass^k is only reported over tasks that have all their trials.
"""

import argparse
import json
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from math import comb
from pathlib import Path

from app import config
from app.agent import make_client

from .harness import MAX_CUSTOMER_TURNS, run_task
from .tasks import TASKS, Task

INFRA_RETRIES = 2


def pass_hat_k(results: dict[str, list[bool]], k: int) -> float:
    """pass^k: the chance that k independent runs of a task ALL succeed, averaged over tasks.
    Unbiased estimate from n >= k trials with c successes: C(c, k) / C(n, k) (τ-bench)."""
    return sum(comb(sum(r), k) / comb(len(r), k) for r in results.values()) / len(results)


class DailyQuotaExhausted(Exception):
    pass


def run_with_retry(task: Task, client) -> dict | None:
    for attempt in range(INFRA_RETRIES + 1):
        try:
            return asdict(run_task(task, client))
        except Exception as e:  # agent failures are graded, not raised, so this is infrastructure
            if "per day" in str(e) or "PerDay" in str(e):
                raise DailyQuotaExhausted(str(e)[:200])
            print(f"  infra error on {task.id} (attempt {attempt + 1}): {str(e)[:120]}", flush=True)
            time.sleep(30)
    return None


def report(tasks: list[Task], runs: list[dict], trials: int) -> dict:
    by_task: dict[str, list[dict]] = defaultdict(list)
    for r in runs:
        by_task[r["task"]].append(r)

    print(f"{'task':<30}{'category':<10}{'passed':>8}   failures")
    print("-" * 100)
    for t in tasks:
        rs = by_task.get(t.id, [])
        n_pass = sum(r["passed"] for r in rs)
        reasons = sorted({c for r in rs for c, ok in r["checks"].items() if not ok})
        mark = "✓" if rs and n_pass == len(rs) else "✗"
        print(f"{mark} {t.id:<28}{t.category:<10}{n_pass:>3}/{len(rs):<4}  {'; '.join(reasons)[:58]}")
        for r in rs:
            for d in r["state_diff"]:
                print(f"{'':42}· {d}")

    complete = {t.id: [r["passed"] for r in by_task[t.id]] for t in tasks if len(by_task[t.id]) >= trials}
    print("-" * 100)
    summary = {"tasks": len(tasks), "trials": trials, "tasks_complete": len(complete), "conversations": len(runs)}
    if len(complete) < len(tasks):
        print(f"{len(tasks) - len(complete)} tasks still have runs to do; resume with the same --out file.")
    if not complete:
        return summary
    summary["pass_hat_k"] = {k: pass_hat_k(complete, k) for k in range(1, trials + 1)}
    for k, v in summary["pass_hat_k"].items():
        print(f"pass^{k}: {v:.1%}")

    print("\nby category (pass^1)")
    cats = defaultdict(dict)
    for t in tasks:
        if t.id in complete:
            cats[t.category][t.id] = complete[t.id]
    summary["by_category"] = {cat: pass_hat_k(res, 1) for cat, res in cats.items()}
    for cat, res in cats.items():
        print(f"  {cat:<10}{pass_hat_k(res, 1):>7.1%}   ({len(res)} tasks)")

    n = len(runs)
    summary.update({
        "customer_turns": sum(len(r["turns"]) for r in runs) / n,
        "hit_turn_limit": sum(r["hit_turn_limit"] for r in runs),
        "policy_blocked_conversations": sum(r["policy_blocks"] > 0 for r in runs),
        "input_tokens": sum(r["input_tokens"] for r in runs) / n,
        "output_tokens": sum(r["output_tokens"] for r in runs) / n,
        "latency_s": sum(r["latency_s"] for r in runs) / n,
    })
    print(f"\nconversations graded: {n}")
    print(f"customer turns per conversation: {summary['customer_turns']:.1f} "
          f"({summary['hit_turn_limit']} hit the {MAX_CUSTOMER_TURNS}-turn limit)")
    print(f"conversations where the policy layer had to block the model: {summary['policy_blocked_conversations']}")
    print(f"agent tokens per conversation: {summary['input_tokens']:,.0f} in / {summary['output_tokens']:,.0f} out")
    print(f"agent latency per conversation: {summary['latency_s']:.1f}s")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("-k", "--filter", default="", help="only tasks whose id contains this")
    parser.add_argument("--category", default="")
    parser.add_argument("--workers", type=int, default=2, help="keep low on free-tier rate limits")
    parser.add_argument("--out", help="results file (JSONL); runs already in it are kept and skipped")
    args = parser.parse_args()

    tasks = [t for t in TASKS if args.filter in t.id and args.category in t.category]
    out = Path(args.out or f"evals/results/{time.strftime('%Y%m%d-%H%M%S')}.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    runs = [json.loads(line) for line in out.read_text().splitlines()] if out.exists() else []
    done = Counter(r["task"] for r in runs)
    jobs = [t for t in tasks for _ in range(max(0, args.trials - done[t.id]))]

    print(f"{len(tasks)} tasks x {args.trials} trials on {config.MODEL} (thinking {config.THINKING_LEVEL}); "
          f"simulator and grader: {config.EVAL_MODEL}")
    print(f"{len(runs)} runs already in {out}, {len(jobs)} to go\n", flush=True)

    client = make_client()
    lock, stop = threading.Lock(), threading.Event()

    def job(task: Task) -> None:
        if stop.is_set():
            return
        try:
            result = run_with_retry(task, client)
        except DailyQuotaExhausted as e:
            if not stop.is_set():
                print(f"Daily API quota used up; stopping. Re-run with --out {out} to resume.\n  {e}", flush=True)
            stop.set()
            return
        if result is not None:
            with lock:
                runs.append(result)
                with out.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(result, ensure_ascii=False, default=str) + "\n")
            print(f"  {'pass' if result['passed'] else 'FAIL'}  {task.id}", flush=True)

    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(job, jobs))

    print()
    summary = report(tasks, runs, args.trials)
    summary.update({"model": config.MODEL, "thinking": config.THINKING_LEVEL, "eval_model": config.EVAL_MODEL})
    out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nall runs: {out}\nsummary:  {out.with_suffix('.summary.json')}")


if __name__ == "__main__":
    main()
