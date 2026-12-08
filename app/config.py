"""Settings, all read from env so the same code runs on my laptop and on the server."""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("DATA_DIR", ROOT / "data"))
DB_PATH = Path(os.getenv("DB_PATH", DATA_DIR / "homenest.db"))
CHECKPOINT_DB = Path(os.getenv("CHECKPOINT_DB", DATA_DIR / "checkpoints.db"))
TRACE_DIR = Path(os.getenv("TRACE_DIR", DATA_DIR / "traces"))
# the docker image bakes the embedding model in here so it isn't downloaded on every cold start
MODEL_CACHE = Path(os.getenv("MODEL_CACHE", DATA_DIR / "models"))

FIXTURES = ROOT / "fixtures" / "seed_data.json"
POLICY_DIR = ROOT / "knowledge" / "policies"

# local dev uses ollama, the deployed app sets MODEL to a hosted one (groq)
MODEL = os.getenv("MODEL", "ollama:qwen3:8b")
# intake and the reply writer are easier jobs, so they can run on a smaller model. on groq each
# model has its own rate limit, so this also splits the load across two budgets
FAST_MODEL = os.getenv("FAST_MODEL", MODEL)
MAX_AGENT_STEPS = int(os.getenv("MAX_AGENT_STEPS", "6"))
REASONING_EFFORT = os.getenv("REASONING_EFFORT", "low")

# "token:lead_id" pairs, comma separated. the dev default is only for my laptop, the server sets its own
LEAD_TOKENS = dict(pair.split(":", 1) for pair in os.getenv("LEAD_TOKENS", "dev-lead-token:lead-dev").split(",") if pair)
# public demo: wipe the data on every start so each visitor gets the same story
RESET_ON_START = os.getenv("RESET_ON_START", "0") == "1"
# when the agent asks a customer for something, their next message within this window answers it
FOLLOW_UP_MINUTES = int(os.getenv("FOLLOW_UP_MINUTES", "30"))
# demo login for customers, one shared password. a real deployment needs real accounts
CUSTOMER_PASSWORD = os.getenv("CUSTOMER_PASSWORD", "homenest-demo")
