from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = ROOT / ".env"
AGENT_CSV = ROOT / "dataset" / "agent_performance.csv"

CONFIDENCE_GATE = 0.65
AUTO_RESOLVE_CONFIDENCE = 0.85
