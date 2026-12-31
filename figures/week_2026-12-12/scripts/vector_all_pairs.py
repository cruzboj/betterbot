"""Fair check: every pair, each method's own best (B variants and C; the shared path is too slow for all pairs)."""
import os, sys, warnings
from itertools import combinations
from pathlib import Path
warnings.filterwarnings("ignore"); REPO = Path(sys.argv[1]); sys.path[:0] = [str(REPO)]; os.chdir(REPO)
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from config.paths import DTW_TABLES_DIR
from src.tools.medoid import kind_medoids, medoid_labels, medoid_leave_one_out
from src.tools.pairs import typical_distance
from src.tools.signals import SIGNALS, dataset_names, kinds_of

names = dataset_names(); kinds = list(kinds_of(names))
ref = {s.key: pd.read_csv(DTW_TABLES_DIR / "references" / f"{s.key}.csv", index_col=0).loc[names, names].to_numpy() for s in SIGNALS}
fresh = {s.key: pd.read_csv(DTW_TABLES_DIR / "fresh" / f"{s.key}.csv", index_col=0)[names] for s in SIGNALS}
fresh_names = list(fresh[SIGNALS[0].key].index); fresh_kinds = list(kinds_of(fresh_names))
fresh = {k: v.loc[fresh_names].to_numpy() for k, v in fresh.items()}
typ = {k: typical_distance(v) for k, v in ref.items()}
right = lambda g, r: sum(a == b for a, b in zip(g, r))
rows = []
for a, b in combinations(ref, 2):
    A, B, FA, FB = ref[a] / typ[a], ref[b] / typ[b], fresh[a] / typ[a], fresh[b] / typ[b]
    row = {"pair": f"{a} + {b}"}
    for method, join in [("sum", np.add), ("sqrt", np.hypot), ("max", np.maximum)]:
        T = join(A, B)
        row[method] = right(medoid_leave_one_out(T, kinds), kinds)
        row[method + " fresh"] = right(medoid_labels(join(FA, FB), T, kinds), fresh_kinds)
    feats = lambda X, Y, m: np.column_stack([X[:, m["factual"]], X[:, m["creative"]], Y[:, m["factual"]], Y[:, m["creative"]]])
    given = []
    for i in range(len(names)):
        m = kind_medoids(A + B, kinds, leave_out=i); tr = [j for j in range(len(names)) if j != i]
        given.append(LogisticRegression(max_iter=1000).fit(feats(A, B, m)[tr], [kinds[j] for j in tr]).predict(feats(A, B, m)[[i]])[0])
    m = kind_medoids(A + B, kinds)
    row["line"] = right(given, kinds)
    row["line fresh"] = right(LogisticRegression(max_iter=1000).fit(feats(A, B, m), kinds).predict(feats(FA, FB, m)), fresh_kinds)
    rows.append(row)
out = pd.DataFrame(rows); out.to_csv(Path(sys.argv[2]), index=False)
for method in ["sum", "sqrt", "max", "line"]:
    best = out.sort_values([method, method + " fresh"], ascending=False).head(3)
    print(f"\n{method}: pairs >= 50/60: {(out[method] >= 50).sum()}, median {out[method].median()}")
    print(best[["pair", method, method + " fresh"]].to_string(index=False))
