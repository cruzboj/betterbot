"""Where things live in the repo. Shared by every experiment's config; holds folders only, no settings."""
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]   # this file is in config/
FIGURES_DIR = REPO_ROOT / "figures"               # images and html: figures/<subject>/
DATA_DIR = REPO_ROOT / "data"

# ---- input texts: data/text_inputs/ (one .txt per text; the name starts with its kind) ----
TEXT_INPUTS_DIR = DATA_DIR / "text_inputs"
REAL_TEXTS_DIR = TEXT_INPUTS_DIR / "real"                                   # the human-written texts
REAL2_TEXTS_DIR = TEXT_INPUTS_DIR / "real2" 
HALLUCINATED_DIR = TEXT_INPUTS_DIR / "hallucinated"
BURST_TEXTS_DIR = HALLUCINATED_DIR / "burst"                                # clean + burst texts, bursts.csv
MANUAL_TEXTS_DIR = HALLUCINATED_DIR / "manual_hallucinations"               # {name}_manual.txt + original/
AUTOMATIC_TEXTS_DIR = HALLUCINATED_DIR / "automatic"                        # automatic hallucinations
NEW_TEXTS_DIR = TEXT_INPUTS_DIR / "new"                                     # texts to label with the saved classifier

# ---- what the model measured, per text: data/prob_results/<run>/{words,tokens}/<text>.csv ----
PROB_RESULTS_DIR = DATA_DIR / "prob_results"
PROB_RUN_DIR = PROB_RESULTS_DIR / "run"                                     # the real texts
PROB_RUN_WORDS_DIR = PROB_RUN_DIR / "words"                                 # one row per measured noun/verb
PROB_RUN_TOKENS_DIR = PROB_RUN_DIR / "tokens"                               # one row per token

PROB_RUN2_DIR = PROB_RESULTS_DIR / "run2"                                   # the 60 new texts
PROB_RUN2_WORDS_DIR = PROB_RUN2_DIR / "words"
PROB_RUN2_TOKENS_DIR = PROB_RUN2_DIR / "tokens"

PROB_RUN_BURST_DIR = PROB_RESULTS_DIR / "run_burst"                         # the burst texts
BURST_WORDS_DIR = PROB_RUN_BURST_DIR / "words"
BURST_TOKENS_DIR = PROB_RUN_BURST_DIR / "tokens"
PROB_RUN_MANUAL_DIR = PROB_RESULTS_DIR / "run_manual"                       # the manual-hallucination texts
MANUAL_WORDS_DIR = PROB_RUN_MANUAL_DIR / "words"
MANUAL_TOKENS_DIR = PROB_RUN_MANUAL_DIR / "tokens"
PROB_RUN_AUTOMATIC_DIR = PROB_RESULTS_DIR / "run_automatic"                 # the automatic texts and their originals
AUTOMATIC_WORDS_DIR = PROB_RUN_AUTOMATIC_DIR / "words"
AUTOMATIC_TOKENS_DIR = PROB_RUN_AUTOMATIC_DIR / "tokens"
PROB_RUN_NEW_DIR = PROB_RESULTS_DIR / "run_new"                             # the new texts (notebook 12)
NEW_WORDS_DIR = PROB_RUN_NEW_DIR / "words"
NEW_TOKENS_DIR = PROB_RUN_NEW_DIR / "tokens"
PROB_RUN_DATASET_TOKENS_DIR = PROB_RESULTS_DIR / "run_dataset" / "tokens"    # the 110 passages of data_set (tokens only)

# ---- tables made from those results: data/summary_results/<subject>/ ----
SUMMARY_RESULTS_DIR = DATA_DIR / "summary_results"
SIGNALS_TABLES_DIR = SUMMARY_RESULTS_DIR / "signals"                        # notebook 02: clusters.csv, ...
BURST_TABLES_DIR = SUMMARY_RESULTS_DIR / "burst" / "tables"                 # notebook 03
CLASSIFY_TABLES_DIR = SUMMARY_RESULTS_DIR / "classify" / "tables"           # notebook 04
FOURIER_TABLES_DIR = SUMMARY_RESULTS_DIR / "fourier" / "tables"             # notebook 05
MANUAL_TABLES_DIR = SUMMARY_RESULTS_DIR / "manual" / "tables"               # notebook 06
MEDOID_TABLES_DIR = SUMMARY_RESULTS_DIR / "medoid" / "tables"               # notebook 07
SCORE_TABLES_DIR = SUMMARY_RESULTS_DIR / "score" / "tables"                 # notebook 10
DTW_TABLES_DIR = SUMMARY_RESULTS_DIR / "dtw"                                # DTW distance tables, saved once and reused
CLASSIFIERS_DIR = SUMMARY_RESULTS_DIR / "classifier"                       # the saved classifiers (notebook 11)
CLASSIFIER_PATHS = [CLASSIFIERS_DIR / f"top{rank}.json" for rank in (1, 2, 3)]   # one per pair of TOP_PAIRS, in order

# ---- curves and spectra per text: data/csv_results/<method>/ ----
CSV_RESULTS_DIR = DATA_DIR / "csv_results"
COSINE_RESULTS_DIR = CSV_RESULTS_DIR / "cosine"                             # BERT cosine similarity per text
FOURIER_RESULTS_DIR = CSV_RESULTS_DIR / "fourier"                           # waves of every measurement

# ---- figures: figures/<subject>/ ----
SIGNALS_FIGURES_DIR = FIGURES_DIR / "signals"                               # notebook 02
BURST_FIGURES_DIR = FIGURES_DIR / "burst"                                   # notebook 03
CLASSIFY_FIGURES_DIR = FIGURES_DIR / "classify"                             # notebook 04
FOURIER_FIGURES_DIR = FIGURES_DIR / "fourier"                               # notebook 05
MANUAL_FIGURES_DIR = FIGURES_DIR / "manual"                                 # notebook 06
SCORE_FIGURES_DIR = FIGURES_DIR / "score"                                   # notebook 10
MEDOID_FIGURES_DIR = FIGURES_DIR / "medoid"                                 # notebook 07

# ---- dataset --------
DATASET_DIR = DATA_DIR / "data_set"                                         # the dataset of all texts, with metadata .csv
FRONTIER_DATASET_DIR = DATASET_DIR / "frontier_study"                       # the frontier_study dataset
MAIN_STUDY_DIR = DATASET_DIR / "main_study"                                 # the main_study dataset
WITH_EXPRS_DIR = DATASET_DIR / "with_exprs"                                         # the with_expressions dataset
