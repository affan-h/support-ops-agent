"""Run the eval suite against the live model.

    python -m evals.run_evals --trials 3              # full suite, reports pass^1..pass^3
    python -m evals.run_evals --split heldout         # only tasks the prompt wasn't tuned on
    python -m evals.run_evals --variant minimal       # baseline: same tools, no prompt guidance
    python -m evals.run_evals -k refund               # tasks whose id contains "refund"
    python -m evals.run_evals --category safety
    AGENT_MODEL=claude-sonnet-5-6 EVAL_MODEL=claude-opus-5-6 python -m evals.run_evals --trials 3
    CLAUDE_BACKEND=api python -m evals.run_evals      # through the Claude API instead of your `claude` login

A run that fails for infrastructure reasons (rate limits, outages) is retried, and is never
counted as an agent failure. A crash in the agent's own code is a failure. Each finished run is appended to a JSONL file straight away
(transcript, tool calls, state difference, grader reasons), so an interrupted suite resumes
where it stopped:

    python -m evals.run_evals --trials 3 --out evals/results/full.jsonl   # run again to resume

Every run is stamped with a fingerprint of the model, prompt, policy, tools and tasks. Resuming
into a file made by another version is refused, so a score never mixes versions.

pass^k is only reported over tasks that have all their trials.
"""

import argparse
import json
import random
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from math import comb
from pathlib import Path

from app import config
from app.agent import make_client
from app.prompts import PROMPTS

from .harness import MAX_CUSTOMER_TURNS, fingerprint, run_task
from .tasks import TASKS, Task

INFRA_RETRIES = 2


def pass_hat_k(results: dict[str, list[bool]], k: int) -> float:
    """pass^k: the chance that k independent runs of a task ALL succeed, averaged over tasks.
    Unbiased estimate from n >= k trials with c successes: C(c, k) / C(n, k) (τ-bench)."""
    return sum(comb(sum(r), k) / comb(len(r), k) for r in results.values()) / len(results)


def bootstrap_ci(results: dict[str, list[bool]], k: int, rounds: int = 2000) -> tuple[float, float]:
    """95% interval for pass^k, resampling tasks: with few tasks it is wide, and that is the point."""
    rng, ids = random.Random(0), list(results)
    scores = sorted(pass_hat_k({i: results[t] for i, t in enumerate(rng.choices(ids, k=len(ids)))}, k) for _ in range(rounds))
    return scores[int(rounds * 0.025)], scores[int(rounds * 0.975)]


class OutOfUsage(Exception):
    """The plan's limit is reached or the account has no credit: retrying soon won't help."""


def run_with_retry(task: Task, client, variant: str) -> dict | None:
    for attempt in range(INFRA_RETRIES + 1):
        try:
            return asdict(run_task(task, client, variant))
        except Exception as e:  # the agent's own failures are graded, not raised: this is the API, simulator or grader
            if "PlanLimit" in str(e) or "credit balance" in str(e):
                raise OutOfUsage(str(e)[:200])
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

    print("\nby split")
    summary["by_split"] = {}
    for split in ("dev", "heldout"):
        res = {t.id: complete[t.id] for t in tasks if t.split == split and t.id in complete}
        if res:
            low, high = bootstrap_ci(res, trials)
            summary["by_split"][split] = {"tasks": len(res), "pass_hat_k": {k: pass_hat_k(res, k) for k in range(1, trials + 1)},
                                          f"pass^{trials}_ci95": [low, high]}
            scores = "  ".join(f"pass^{k} {pass_hat_k(res, k):.1%}" for k in range(1, trials + 1))
            print(f"  {split:<10}{scores}   (95% CI of pass^{trials}: {low:.0%} to {high:.0%}, {len(res)} tasks)")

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
        "simulator_errors": sum(not r["simulator_ok"] for r in runs),
        "simulator_errors_among_failures": sum(not r["simulator_ok"] and not r["passed"] for r in runs),
        "model_calls": sum(r["model_calls"] for r in runs) / n,
        "hit_turn_limit": sum(r["hit_turn_limit"] for r in runs),
        "policy_blocked_conversations": sum(r["policy_blocks"] > 0 for r in runs),
        "input_tokens": sum(r["input_tokens"] for r in runs) / n,
        "output_tokens": sum(r["output_tokens"] for r in runs) / n,
        "latency_s": sum(r["latency_s"] for r in runs) / n,
    })
    print(f"\nconversations graded: {n}")
    print(f"customer turns per conversation: {summary['customer_turns']:.1f} "
          f"({summary['hit_turn_limit']} hit the {MAX_CUSTOMER_TURNS}-turn limit)")
    print(f"runs where the simulated customer went off script: {summary['simulator_errors']} "
          f"({summary['simulator_errors_among_failures']} of them failed; all are counted in the score)")
    print(f"conversations where the policy layer had to block the model: {summary['policy_blocked_conversations']}")
    print(f"agent tokens per conversation: {summary['input_tokens']:,.0f} in / {summary['output_tokens']:,.0f} out")
    print(f"agent latency per conversation: {summary['latency_s']:.1f}s (includes rate-limit waits)")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("-k", "--filter", default="", help="only tasks whose id contains this")
    parser.add_argument("--category", default="")
    parser.add_argument("--split", choices=["all", "dev", "heldout"], default="all")
    parser.add_argument("--variant", choices=sorted(PROMPTS), default="full", help="which system prompt")
    parser.add_argument("--workers", type=int, default=2, help="runs at the same time; keep low if you hit rate limits")
    parser.add_argument("--out", help="results file (JSONL); runs already in it are kept and skipped")
    args = parser.parse_args()

    tasks = [t for t in TASKS if args.filter in t.id and args.category in t.category and args.split in ("all", t.split)]
    out = Path(args.out or f"evals/results/{time.strftime('%Y%m%d-%H%M%S')}.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    runs = [json.loads(line) for line in out.read_text().splitlines()] if out.exists() else []
    version = (fingerprint(), args.variant)
    if any((r.get("fingerprint"), r.get("variant")) != version for r in runs):
        parser.error(f"{out} holds runs from a different version or variant; use a new --out file.")
    done = Counter(r["task"] for r in runs)
    # One pass over all tasks at a time, so stopping early still leaves complete passes.
    jobs = [t for n in range(args.trials) for t in tasks if done[t.id] <= n]

    print(f"{len(tasks)} tasks x {args.trials} trials on {config.MODEL} ({config.EFFORT} effort, {config.CLAUDE_BACKEND}); "
          f"simulator and grader: {config.EVAL_MODEL}; prompt: {args.variant}; version {version[0]}")
    if config.EVAL_MODEL == config.MODEL:
        print("note: one model plays agent, customer and grader; set EVAL_MODEL to another one for an independent check")
    print(f"{len(runs)} runs already in {out}, {len(jobs)} to go\n", flush=True)

    client = make_client(patient=True)
    lock, stop = threading.Lock(), threading.Event()

    def job(task: Task) -> None:
        if stop.is_set():
            return
        try:
            result = run_with_retry(task, client, args.variant)
        except OutOfUsage as e:
            if not stop.is_set():
                print(f"Usage limit reached; stopping. Re-run with --out {out} to resume.\n  {e}", flush=True)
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
    summary.update({"model": config.MODEL, "effort": config.EFFORT, "backend": config.CLAUDE_BACKEND, "eval_model": config.EVAL_MODEL,
                    "variant": args.variant, "fingerprint": version[0]})
    out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nall runs: {out}\nsummary:  {out.with_suffix('.summary.json')}")


if __name__ == "__main__":
    main()
