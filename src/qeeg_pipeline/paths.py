"""Repository paths. The only place that knows where the package sits relative to the repo root."""
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "configs"
MONTAGE_DIR = CONFIG_DIR / "montages"
