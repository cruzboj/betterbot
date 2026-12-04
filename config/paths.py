"""Where things live in the repo. Shared by every experiment's config; holds folders only, no settings."""
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]   # this file is in config/
FIGURES_DIR = REPO_ROOT / "figures"               # images and html: figures/<subject>/
DATA_DIR = REPO_ROOT / "data"

# ---- input texts: data/text_inputs/ ----
TEXT_INPUTS_DIR = DATA_DIR / "text_inputs"
REAL_TEXTS_DIR = TEXT_INPUTS_DIR / "real"                                   # the human-written texts
HALLUCINATED_DIR = TEXT_INPUTS_DIR / "hallucinated"
BURST_TEXTS_DIR = HALLUCINATED_DIR / "burst"                                # Qwen texts with a hot burst
MANUAL_TEXTS_DIR = HALLUCINATED_DIR / "manual_hallucinations"               # hand-planted hallucinations
AUTOMATIC_TEXTS_DIR = HALLUCINATED_DIR / "automatic"                        # automatic hallucinations

# ---- model output per text: data/prob_results/<run>/{tokens,words}/<text>.csv ----
PROB_RESULTS_DIR = DATA_DIR / "prob_results"
PROB_RUN_DIR = PROB_RESULTS_DIR / "run"                                     # the real texts
PROB_RUN_BURST_DIR = PROB_RESULTS_DIR / "run_burst"                         # the burst texts
PROB_RUN_MANUAL_DIR = PROB_RESULTS_DIR / "run_manual"                       # the manual-hallucination texts
