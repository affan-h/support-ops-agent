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
MODEL_TIMEOUT_S = 30  # per request, before the client retries
# Model for the eval's simulated customer and grader. Not the agent's model, so the agent
# isn't graded by itself; a larger model would be better still, if your quota allows one.
EVAL_MODEL = os.getenv("EVAL_MODEL", "gemini-3.1-flash-lite")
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
