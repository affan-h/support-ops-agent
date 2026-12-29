"""Central configuration. Everything tunable lives here (or in .env)."""

import os
from datetime import date

from dotenv import load_dotenv

load_dotenv()

# --- Model settings -------------------------------------------------------
# Claude Haiku is fast and cheap, and is the model the published eval score belongs to.
MODEL = os.getenv("AGENT_MODEL", "claude-haiku-5-5")
# How much the model thinks before answering: low | medium | high | xhigh | max.
# Compare settings with the evals: more effort = slower and more tokens.
EFFORT = os.getenv("AGENT_EFFORT", "low")
# "cli" sends each call through the `claude` command and the login of whoever runs the server, so it
# is for your own machine only (app/claude_cli.py). "api" calls the Claude API and needs a key.
CLAUDE_BACKEND = os.getenv("CLAUDE_BACKEND", "cli")
if CLAUDE_BACKEND not in ("api", "cli"):
    raise ValueError(f"CLAUDE_BACKEND must be 'api' or 'cli', not {CLAUDE_BACKEND!r}")
MAX_OUTPUT_TOKENS = 8192
MODEL_TIMEOUT_S = 30  # per request, before the client retries
# Model for the eval's simulated customer and grader. Not the agent's model, so the agent
# isn't graded by itself, and a stronger one.
EVAL_MODEL = os.getenv("EVAL_MODEL", "claude-sonnet-5-6")
# Hard cap on model calls per customer message, so a confused agent can't loop forever.
MAX_AGENT_STEPS = 10

# The store the agent works for. Shown to the model and in the UI.
STORE_NAME = os.getenv("STORE_NAME", "BazaarBox")

# --- Access ----------------------------------------------------------------
# Demo mode creates sample logins (shown on the sign-in forms) and allows resetting the data.
# With DEMO_MODE=0 no logins are created, so nobody can sign in until you add some.
DEMO_MODE = os.getenv("DEMO_MODE", "1") == "1"
DEMO_PASSWORD = os.getenv("DEMO_PASSWORD", "resolve-demo")
SESSION_HOURS = 8
COOKIE_SECURE = os.getenv("COOKIE_SECURE", "0") == "1"  # set to 1 behind HTTPS

# --- Simulation settings --------------------------------------------------
# The store runs on a fixed "today" so the seed data and the evals stay
# reproducible. 2026-11-20 is a Friday.
TODAY = date.fromisoformat(os.getenv("SIM_TODAY", "2026-11-20"))
DB_PATH = os.getenv("DB_PATH", "data/store.db")
TRACE_DIR = os.getenv("TRACE_DIR", "traces")
