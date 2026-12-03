"""Project-local defaults, independent of the shell's current directory."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CAPTURES = ROOT / "captures"
HAND_EYE_CAPTURES = CAPTURES / "hand_eye"
EFORT_SDK = ROOT.parent / "SDK接口_V2.8"
IMAGES_2D = ROOT / "images_2d"
RESULTS = ROOT / "results"
ENV_FILE = ROOT / ".env"
LAB_SETTINGS = ROOT / ".lab_settings.ini"
