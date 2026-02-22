from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
RESOURCE_DIR = DATA_DIR / "resources"
MODEL_DIR = PROJECT_ROOT / "models"

LABELS = ["weak", "medium", "strong"]
DEFAULT_MAX_LEN = 32
DEFAULT_WORDLIST_PATH = RESOURCE_DIR / "common_passwords.txt"
