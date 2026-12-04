"""Minimal observability: every event in a conversation goes to a JSONL file.

One line per event (user message, model call, tool call, reply). Open a file in
traces/ to see exactly what the agent saw, thought (summarized), did and spent.
The same events map directly onto OpenTelemetry spans or Langfuse traces.
"""

import json
import time
import uuid
from pathlib import Path

from .config import TRACE_DIR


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
