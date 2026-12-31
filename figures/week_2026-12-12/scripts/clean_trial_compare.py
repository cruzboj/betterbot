"""Compare, on the 10 trial texts: old vs cleaned text, and single-number vs vector curves.

Vector 1 (probabilities): per word, the 5 guess probabilities, largest first (missing guesses = 0).
Vector 2 (meaning distances): per word, GloVe distance from the real word to guess 1..5 (words with a missing
value are skipped, like the single-number curves skip them).
"""
import os, sys, warnings
from pathlib import Path
os.environ.setdefault("HF_HUB_OFFLINE", "1"); warnings.filterwarnings("ignore")
REPO = Path(sys.argv[1]); sys.path[:0] = [str(REPO)]; os.chdir(REPO)
import numpy as np, pandas as pd
from tslearn.metrics import cdist_dtw, dtw
from tslearn.utils import to_time_series_dataset
from config.paths import DTW_TABLES_DIR, PROB_RESULTS_DIR
from config.qwen_config import DTW_WINDOW_SHARE, MODEL_NAME
from src.tools.dtw import window_radius
from src.tools.embeddings import glove_distance
from src.tools.medoid import medoid_leave_one_out
from src.tools.pairs import typical_distance
from src.tools.signals import curve, dataset_names, kinds_of, load_tables, real_lemma

TEXTS = ["factual_gut_fabre_spider", "factual_brit1911_coal", "factual_wiki_antibiotic", "factual_wiki_volcano",
         "factual_gov_nasa_sun", "creative_poem_raven", "creative_poem_whitman", "creative_jokes_2",
         "creative_gut_alice", "creative_gut_sherlock"]
kinds = list(kinds_of(TEXTS))
NEW = PROB_RESULTS_DIR / "run_clean_trial"
old_words, old_tokens = load_tables(TEXTS, MODEL_NAME)
new_words, new_tokens = load_tables(TEXTS, MODEL_NAME, NEW / "words", NEW / "tokens")


def probability_vectors(table):
    rows = []
    for probs in table["candidate_probs"].astype(str):
        values = sorted((float(p) for p in probs.split()), reverse=True)[:5]
        rows.append(values + [0.0] * (5 - len(values)))
    return np.array(rows)


def meaning_vectors(table):
    rows = []
    for _i, row in table.iterrows():
        real = real_lemma(row["word"], row["pos"])
        distances = [glove_distance(guess, real) for guess in row["candidates"].split()[:5]]
        if len(distances) == 5 and all(d is not None for d in distances):
            rows.append([float(d) for d in distances])
    return np.array(rows)


SINGLE = {"max_prob_per_word": ("word", "max_prob"), "glove_top1": ("word", "glove_top1"),
          "glove_top5": ("word", "glove_top5"), "glove_top3": ("word", "glove_top3")}


def curves(words, tokens):
    out = {key: [curve(words[n], column) for n in TEXTS] for key, (_axis, column) in SINGLE.items()}
    out["vector 1: 5 probabilities"] = [probability_vectors(words[n]) for n in TEXTS]
    out["vector 2: 5 GloVe distances"] = [meaning_vectors(words[n]) for n in TEXTS]
    return out


old, new = curves(old_words, old_tokens), curves(new_words, new_tokens)

# 1. what cleaning changed per text: words measured, and how far the cleaned curve moved from the old one,
#    in units of the signal's typical distance between two different texts (1 = as different as another text)
typical_60 = {key: typical_distance(pd.read_csv(DTW_TABLES_DIR / "references" / f"{key}.csv", index_col=0).to_numpy())
              for key in SINGLE}
moved = []
for i, name in enumerate(TEXTS):
    row = {"text": name, "words before": len(old_words[name]), "words after": len(new_words[name]),
           "tokens before": len(old_tokens[name]), "tokens after": len(new_tokens[name])}
    for key in SINGLE:
        radius = window_radius(old[key], DTW_WINDOW_SHARE)
        row[f"moved: {key}"] = round(dtw(old[key][i], new[key][i], global_constraint="sakoe_chiba",
                                         sakoe_chiba_radius=radius) / typical_60[key], 2)
    moved.append(row)
moved = pd.DataFrame(moved)

# 2. number vs vector on the 10 texts: leave-one-out nearest medoid, and how far apart the kinds are
#    (median distance to the other kind / median distance within the kind; above 1 = the kinds are apart)
def separation(table):
    same, other = [], []
    for i in range(len(TEXTS)):
        for j in range(len(TEXTS)):
            if i != j:
                (same if kinds[i] == kinds[j] else other).append(table[i, j])
    return np.median(other) / np.median(same)


results = []
for key in old:
    row = {"signal": key}
    for label, c in (("old", old[key]), ("cleaned", new[key])):
        table = cdist_dtw(to_time_series_dataset(c), global_constraint="sakoe_chiba",
                          sakoe_chiba_radius=window_radius(c, DTW_WINDOW_SHARE))
        given = medoid_leave_one_out(table, kinds)
        row[f"{label}: right of 10"] = sum(g == k for g, k in zip(given, kinds))
        row[f"{label}: kinds apart"] = round(separation(table), 2)
        row[f"{label}: wrong"] = ", ".join(n.split("_", 1)[1] for n, g, k in zip(TEXTS, given, kinds) if g != k)
    results.append(row)
results = pd.DataFrame(results)

out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
moved.to_csv(out / "cleaning_moved.csv", index=False); results.to_csv(out / "number_vs_vector.csv", index=False)
pd.set_option("display.width", 250)
print(moved.to_string(index=False)); print(); print(results.to_string(index=False))
