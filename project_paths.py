"""Project-local defaults, independent of the shell's current directory."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CAPTURES = ROOT / "captures"
RESULTS = ROOT / "results"
ENV_FILE = ROOT / ".env"
