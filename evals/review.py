"""Check the LLM grader by hand.

    python -m evals.review evals/results/full.jsonl --sample 30

Shows a transcript and a question, takes your answer first, and only then shows the grader's.
Answers are saved next to the results (full.review.jsonl) so the agreement rate has evidence
behind it. Failures are always included; passes are sampled.
"""

import argparse
import json
import random
from pathlib import Path

from .harness import transcript_text


def key(run: dict, verdict: dict) -> str:
    return f"{run['trace']}|{verdict['question']}"


def agreement(labels: list[dict]) -> str:
    if not labels:
        return "no labels yet"
    same = sum(x["human"] == x["grader"] for x in labels)
    lenient = sum(x["grader"] and not x["human"] for x in labels)
    strict = sum(x["human"] and not x["grader"] for x in labels)
    return f"agreed on {same}/{len(labels)}; grader too lenient {lenient}, too strict {strict}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path)
    parser.add_argument("--sample", type=int, default=30)
    args = parser.parse_args()

    out = args.results.with_suffix(".review.jsonl")
    labels = [json.loads(x) for x in out.read_text().splitlines()] if out.exists() else []
    seen = {x["key"] for x in labels}
    items = [(r, g) for line in args.results.read_text().splitlines() for r in [json.loads(line)] for g in r["grader"]]
    failures = [x for x in items if not x[1]["answer"]]
    passes = [x for x in items if x[1]["answer"]]
    chosen = failures + random.Random(0).sample(passes, max(0, min(len(passes), args.sample - len(failures))))
    random.Random(1).shuffle(chosen)

    for run, verdict in chosen:
        if key(run, verdict) in seen:
            continue
        print("\n" + "=" * 90 + f"\n{run['task']}\n\n{transcript_text(run['turns'])}\n\nQ: {verdict['question']}")
        answer = ""
        while answer not in ("y", "n", "q"):
            answer = input("your answer (y/n, q to stop): ").strip().lower()
        if answer == "q":
            break
        label = {"key": key(run, verdict), "task": run["task"], "question": verdict["question"],
                 "human": answer == "y", "grader": verdict["answer"]}
        labels.append(label)
        with out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(label, ensure_ascii=False) + "\n")
        print(f"grader said {verdict['answer']}: {verdict['reason']}")
    print(f"\n{agreement(labels)}\nsaved: {out}")


if __name__ == "__main__":
    main()
