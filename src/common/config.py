import os
from pathlib import Path
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")

DATABASE_PATH = ROOT / "outputs" / "agent.db"
AUDIT_PATH = ROOT / "outputs" / "reports" / "agent_audit.jsonl"

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
OPENROUTER_MODEL = os.getenv(
    "OPENROUTER_MODEL",
    "openai/gpt-4o-mini",
)

MAX_AGENT_ITERATIONS = 15
MAX_AGENT_COST_USD = 0.25
API_KEY = os.getenv("API_KEY", "apikey")