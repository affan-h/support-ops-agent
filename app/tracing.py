"""Minimal observability: every event in a conversation goes to a JSONL file.

One line per event (user message, model call, tool call, reply). Open a file in
traces/ to see exactly what the agent saw, thought (summarized), did and spent.
Production teams use tools like Langfuse or OpenTelemetry for this; the idea is
the same.
"""

import json
import time
import uuid
from pathlib import Path

from .config import PRICES, TRACE_DIR


def estimate_cost(model: str, input_tokens: int, output_tokens: int, cached_tokens: int = 0) -> float:
    """USD estimate from config.PRICES; 0 if the model has no price entry (e.g. free tier)."""
    p = PRICES.get(model)
    if not p:
        return 0.0
    uncached = max(input_tokens - cached_tokens, 0)
    return (uncached * p["input"] + cached_tokens * p.get("cached", p["input"]) + output_tokens * p["output"]) / 1_000_000


class Tracer:
    def __init__(self, session_id: str | None = None, enabled: bool = True):
        self.session_id = session_id or uuid.uuid4().hex[:12]
        self.enabled = enabled
        self.path = Path(TRACE_DIR) / f"{self.session_id}.jsonl"
        if enabled:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, event: str, **data) -> None:
        if not self.enabled:
            return
        record = {"ts": round(time.time(), 3), "session": self.session_id, "event": event, **data}
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
