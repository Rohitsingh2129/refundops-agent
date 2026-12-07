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

FIXTURES = ROOT / "fixtures" / "seed_data.json"
POLICY_DIR = ROOT / "knowledge" / "policies"

# local dev uses ollama, the deployed app sets MODEL to a hosted one (groq)
MODEL = os.getenv("MODEL", "ollama:qwen3:8b")
MAX_AGENT_STEPS = int(os.getenv("MAX_AGENT_STEPS", "6"))
