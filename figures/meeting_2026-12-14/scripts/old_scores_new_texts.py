"""The old score (curves + DTW, last week's top 1-3 classifiers) of the 60 new texts -> tables/old_scores_new_texts.csv
Run from the repo root: python figures/meeting_2026-12-14/scripts/old_scores_new_texts.py"""
import sys
from pathlib import Path

sys.path.insert(0, ".")
import pandas as pd

from config.paths import CLASSIFIER_PATHS, PROB_RUN2_TOKENS_DIR, PROB_RUN2_WORDS_DIR
from config.qwen_config import MODEL_NAME
from src.tools import classifier, creativity, signals
from src.tools.vector import text_names

names = text_names(PROB_RUN2_TOKENS_DIR)
word_tables, token_tables = signals.load_tables(names, MODEL_NAME, PROB_RUN2_WORDS_DIR, PROB_RUN2_TOKENS_DIR)
rows = []
for number, path in enumerate(CLASSIFIER_PATHS, start=1):
    saved = classifier.load_classifier(path)
    curves = {key: signals.curves_of(signals.signal_by_key(key), names, word_tables, token_tables) for key in saved["signals"]}
    for position, name in enumerate(names):
        result = classifier.classify(saved, {key: of_signal[position] for key, of_signal in curves.items()})
        ratio = creativity.creativity_ratio(result["to factual medoid"], result["to creative medoid"])
        rows.append({"classifier": number, "text": name, "label": result["label"],
                     "old": creativity.score_100([ratio], saved["human ratios"])[0]})
pd.DataFrame(rows).to_csv(Path(__file__).parents[1] / "tables" / "old_scores_new_texts.csv", index=False)
