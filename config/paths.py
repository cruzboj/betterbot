"""Where things live in the repo. Shared by every experiment's config; holds folders only, no settings."""
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]   # this file is in config/
FIGURES_DIR = REPO_ROOT / "figures"               # images and html: figures/<subject>/
