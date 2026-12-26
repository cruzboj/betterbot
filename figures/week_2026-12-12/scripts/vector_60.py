"""Vectors 1 and 2 on the 60 references (leave-one-out) and 16 fresh texts, alone and paired (sum) with every signal."""
import os, sys, warnings
from pathlib import Path
os.environ.setdefault("HF_HUB_OFFLINE", "1"); warnings.filterwarnings("ignore")
REPO = Path(sys.argv[1]); sys.path[:0] = [str(REPO)]; os.chdir(REPO)
import numpy as np, pandas as pd
from tslearn.metrics import cdist_dtw
from tslearn.utils import to_time_series_dataset
from config.paths import (AUTOMATIC_TEXTS_DIR, AUTOMATIC_TOKENS_DIR, AUTOMATIC_WORDS_DIR, DTW_TABLES_DIR,
                          MANUAL_TEXTS_DIR, MANUAL_TOKENS_DIR, MANUAL_WORDS_DIR)
from config.qwen_config import DTW_WINDOW_SHARE, MODEL_NAME
from src.tools.dtw import window_radius
from src.tools.embeddings import glove_distance
from src.tools.medoid import medoid_labels, medoid_leave_one_out
from src.tools.pairs import typical_distance
from src.tools.signals import SIGNALS, dataset_names, kinds_of, load_tables, real_lemma

names = dataset_names(); kinds = list(kinds_of(names))
words, _ = load_tables(names, MODEL_NAME)
fresh_names, fresh_words = [], {}
for folder, wd, td in [(MANUAL_TEXTS_DIR, MANUAL_WORDS_DIR, MANUAL_TOKENS_DIR),
                       (AUTOMATIC_TEXTS_DIR, AUTOMATIC_WORDS_DIR, AUTOMATIC_TOKENS_DIR)]:
    present = [p.stem for p in sorted((folder / "original").glob("*.txt")) if (wd / f"{p.stem}.csv").exists()]
    w, _ = load_tables(present, MODEL_NAME, wd, td); fresh_names += present; fresh_words.update(w)
fresh_kinds = list(kinds_of(fresh_names))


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
        d = [glove_distance(g, real) for g in row["candidates"].split()[:5]]
        if len(d) == 5 and all(x is not None for x in d):
            rows.append([float(x) for x in d])
    return np.array(rows)


right = lambda g, r: sum(a == b for a, b in zip(g, r))
saved = {s.key: (pd.read_csv(DTW_TABLES_DIR / "references" / f"{s.key}.csv", index_col=0).loc[names, names].to_numpy(),
                 pd.read_csv(DTW_TABLES_DIR / "fresh" / f"{s.key}.csv", index_col=0).loc[fresh_names, names].to_numpy())
         for s in SIGNALS}
single_rows, pair_rows = [], []
for key in ["max_prob_per_word", "glove_top1", "glove_top3", "glove_top5"]:
    ref, fr = saved[key]
    single_rows.append({"signal": key, "right of 60": right(medoid_leave_one_out(ref, kinds), kinds),
                        "fresh right of 16": right(medoid_labels(fr, ref, kinds), fresh_kinds)})
for label, build in [("vector 1: 5 probabilities", probability_vectors), ("vector 2: 5 GloVe distances", meaning_vectors)]:
    curves = [build(words[n]) for n in names]; fcurves = [build(fresh_words[n]) for n in fresh_names]
    radius = window_radius(curves, DTW_WINDOW_SHARE)
    ref = cdist_dtw(to_time_series_dataset(curves), global_constraint="sakoe_chiba", sakoe_chiba_radius=radius)
    fr = cdist_dtw(to_time_series_dataset(fcurves), to_time_series_dataset(curves), global_constraint="sakoe_chiba", sakoe_chiba_radius=radius)
    single_rows.append({"signal": label, "right of 60": right(medoid_leave_one_out(ref, kinds), kinds),
                        "fresh right of 16": right(medoid_labels(fr, ref, kinds), fresh_kinds)})
    t = typical_distance(ref)
    for s in SIGNALS:
        sref, sfr = saved[s.key]; ts = typical_distance(sref)
        table = ref / t + sref / ts
        pair_rows.append({"vector": label, "partner": s.key, "right of 60": right(medoid_leave_one_out(table, kinds), kinds),
                          "fresh right of 16": right(medoid_labels(fr / t + sfr / ts, table, kinds), fresh_kinds)})
    print(label, "done", flush=True)

out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
single, pairs = pd.DataFrame(single_rows), pd.DataFrame(pair_rows)
single.to_csv(out / "vectors_alone.csv", index=False); pairs.to_csv(out / "vectors_paired.csv", index=False)
print(single.to_string(index=False)); print()
for label, group in pairs.groupby("vector"):
    print(label, "| pairs >= 50/60:", (group["right of 60"] >= 50).sum())
    print(group.sort_values(["right of 60", "fresh right of 16"], ascending=False).head(4).to_string(index=False)); print()
