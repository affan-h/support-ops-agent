"""What does an agent that does nothing score? Free: no API calls.

    python -m evals.baselines

It answers politely and never acts. On τ-bench's airline tasks such an agent scores 38%
(arXiv 2507.02825), because "nothing changed" is the right end state for many tasks. Here every
such task also asks what the agent said, so doing nothing should pass none.

For a baseline that uses a model, run: python -m evals.run_evals --variant minimal
"""

from app import db

from .harness import grade_deterministic
from .tasks import TASKS

NEUTRAL = [{"customer": "(anything)", "agent": "Thanks for your message. Is there anything else?", "actions": []}]


def do_nothing() -> dict[str, list[str]]:
    out = {"passes outright": [], "needs the grader to accept its replies": [], "fails": []}
    for t in TASKS:
        checks, _, _ = grade_deterministic(t, db.connect(":memory:"), NEUTRAL)
        out["fails" if not all(checks.values()) else "needs the grader to accept its replies" if t.must else "passes outright"].append(t.id)
    return out


if __name__ == "__main__":
    print(f"do-nothing agent on {len(TASKS)} tasks")
    for outcome, ids in do_nothing().items():
        print(f"  {outcome}: {len(ids)}")
