"""Central configuration. Everything tunable lives here (or in .env)."""

import os
from datetime import date

from dotenv import load_dotenv

load_dotenv()

# --- Model settings -------------------------------------------------------
# Any Gemini model with function calling works. gemini-3.5-flash-lite has a generous
# free tier; try gemini-3.8-flash for a stronger (but rate-limited on free tier) model.
MODEL = os.getenv("AGENT_MODEL", "gemini-3.5-flash-lite")
# How hard the model thinks before answering: minimal | low | medium | high.
# Compare settings with the evals: more thinking = slower and more tokens.
THINKING_LEVEL = os.getenv("AGENT_THINKING", "low")
MAX_OUTPUT_TOKENS = 8192
# Hard cap on model calls per customer message, so a confused agent can't loop forever.
MAX_AGENT_STEPS = 10

# Optional price table (USD per 1M tokens) for cost estimates in traces/evals.
# Fill in from https://ai.google.dev/gemini-api/docs/pricing for your model; on the
# free tier the real cost is $0, so token counts are what the evals report.
PRICES: dict[str, dict[str, float]] = {
    # "gemini-3.8-flash": {"input": 0.0, "output": 0.0, "cached": 0.0},
}

# --- Simulation settings --------------------------------------------------
# The store runs on a fixed "today" so the seed data and the evals stay
# reproducible. 2026-11-20 is a Friday.
TODAY = date.fromisoformat(os.getenv("SIM_TODAY", "2026-11-20"))
DB_PATH = os.getenv("DB_PATH", "data/store.db")
TRACE_DIR = os.getenv("TRACE_DIR", "traces")
