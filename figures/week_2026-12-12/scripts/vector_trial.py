"""Trial: 5 ways to join a pair's two signals, top 10 pairs, 60 references (leave-one-out) + 16 fresh texts."""
import os, sys, warnings
from pathlib import Path
os.environ.setdefault("HF_HUB_OFFLINE", "1"); warnings.filterwarnings("ignore")
REPO = Path(sys.argv[1]); sys.path[:0] = [str(REPO)]; os.chdir(REPO)
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from tslearn.metrics import cdist_dtw
from tslearn.utils import to_time_series_dataset
from config.paths import (AUTOMATIC_TEXTS_DIR, AUTOMATIC_TOKENS_DIR, AUTOMATIC_WORDS_DIR, DTW_TABLES_DIR,
                          MANUAL_TEXTS_DIR, MANUAL_TOKENS_DIR, MANUAL_WORDS_DIR)
from config.qwen_config import DTW_WINDOW_SHARE, MODEL_NAME
from src.tools.dtw import window_radius
from src.tools.medoid import kind_medoids, medoid_labels, medoid_leave_one_out
from src.tools.pairs import pair_table, typical_distance
from src.tools.signals import dataset_names, kinds_of, load_tables, signal_by_key

names = dataset_names(); kinds = list(kinds_of(names))
words, _ = load_tables(names, MODEL_NAME)
fresh_names, fresh_words = [], {}
for folder, wd, td in [(MANUAL_TEXTS_DIR, MANUAL_WORDS_DIR, MANUAL_TOKENS_DIR),
                       (AUTOMATIC_TEXTS_DIR, AUTOMATIC_WORDS_DIR, AUTOMATIC_TOKENS_DIR)]:
    present = [p.stem for p in sorted((folder / "original").glob("*.txt")) if (wd / f"{p.stem}.csv").exists()]
    w, _ = load_tables(present, MODEL_NAME, wd, td); fresh_names += present; fresh_words.update(w)
fresh_kinds = list(kinds_of(fresh_names))


def table(key, fresh=False):
    folder, rows = ("fresh", fresh_names) if fresh else ("references", names)
    return pd.read_csv(DTW_TABLES_DIR / folder / f"{key}.csv", index_col=0).loc[rows, names].to_numpy()


def right(given, real):
    return sum(g == r for g, r in zip(given, real))


def shared_path_curve(word_table, col_a, col_b, ta, tb):
    a = word_table[col_a].to_numpy(float); b = word_table[col_b].to_numpy(float)
    both = ~np.isnan(a) & ~np.isnan(b)
    return np.column_stack([a[both] / ta, b[both] / tb])   # dtw(x/t) = dtw(x)/t, so each signal's typical is 1


top = pd.read_csv(REPO / "data/summary_results/medoid/tables/top_10_pairs.csv")
rows = []
for key_a, key_b in zip(top["signal a"], top["signal b"]):
    Ta, Tb, Fa, Fb = table(key_a), table(key_b), table(key_a, True), table(key_b, True)
    ta, tb = typical_distance(Ta), typical_distance(Tb)
    ref, fr = {}, {}
    ref["sum"], fr["sum"] = Ta / ta + Tb / tb, Fa / ta + Fb / tb
    ref["sqrt(a2+b2)"], fr["sqrt(a2+b2)"] = np.hypot(Ta / ta, Tb / tb), np.hypot(Fa / ta, Fb / tb)
    ref["max(a,b)"], fr["max(a,b)"] = np.maximum(Ta / ta, Tb / tb), np.maximum(Fa / ta, Fb / tb)

    # A: one DTW path for both signals (a token signal is swapped for its per-word version)
    col_a, col_b = [signal_by_key(k.replace("_per_token", "_per_word")).column for k in (key_a, key_b)]
    curves = [shared_path_curve(words[n], col_a, col_b, ta, tb) for n in names]
    fcurves = [shared_path_curve(fresh_words[n], col_a, col_b, ta, tb) for n in fresh_names]
    radius = window_radius(curves, DTW_WINDOW_SHARE)
    ref["shared path"] = cdist_dtw(to_time_series_dataset(curves), global_constraint="sakoe_chiba", sakoe_chiba_radius=radius)
    fr["shared path"] = cdist_dtw(to_time_series_dataset(fcurves), to_time_series_dataset(curves),
                                  global_constraint="sakoe_chiba", sakoe_chiba_radius=radius)

    row = {"pair": f"{key_a} + {key_b}"}
    for method in ref:
        row[method] = f"{right(medoid_leave_one_out(ref[method], kinds), kinds)} | {right(medoid_labels(fr[method], ref[method], kinds), fresh_kinds)}"

    # C: each text = its 4 distances to the two centres (2 signals), split by a line; centres found without the text
    def feats(A, B, m):
        return np.column_stack([A[:, m["factual"]] / ta, A[:, m["creative"]] / ta, B[:, m["factual"]] / tb, B[:, m["creative"]] / tb])
    given = []
    for i in range(len(names)):
        m = kind_medoids(ref["sum"], kinds, leave_out=i)
        X = feats(Ta, Tb, m); train = [j for j in range(len(names)) if j != i]
        model = LogisticRegression(max_iter=1000).fit(X[train], [kinds[j] for j in train])
        given.append(model.predict(X[[i]])[0])
    m = kind_medoids(ref["sum"], kinds)
    model = LogisticRegression(max_iter=1000).fit(feats(Ta, Tb, m), kinds)
    row["line on 4 distances"] = f"{right(given, kinds)} | {right(model.predict(feats(Fa, Fb, m)), fresh_kinds)}"
    rows.append(row); print(row, flush=True)

out = pd.DataFrame(rows)
out.to_csv(Path(sys.argv[2]), index=False)
print(out.to_string(index=False))
