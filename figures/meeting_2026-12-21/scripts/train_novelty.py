"""Main study. Every expression of the 100 stories (the dataset's own list) gets its votes (rated: its rating; not rated:
writers who highlighted it), Qwen's vector and our signals. Settings are chosen by 5-fold CV on the 35 training pairs;
with --test the chosen setting is fit on all 70 training stories and scored once on the 30 locked stories.
argv: repo, vectors folder, out folder [--test reading layer use_signals n_components C]"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, cohen_kappa_score
repo = Path(sys.argv[1]); sys.path.insert(0, str(repo))
from src.tools import signals
from src.tools.expressions import votes_of_pieces, votes_format
from src.tools.novelty_scorer import NoveltyScorer
from config.qwen_config import MODEL_NAME
vec_dir, out = Path(sys.argv[2]), Path(sys.argv[3])
passages = pd.read_csv(repo / "data/data_set/main_study/passages_main.csv").set_index("gen_passage_id")
test_seeds = set(pd.read_csv(repo / "figures/meeting_2026-12-21/tables/test_pairs.csv").seed_passage_id)
r = pd.read_csv(repo / "data/data_set/main_study/ratings_main.csv")
rated = r.groupby(["gen_passage_id", "expression"]).novel.sum()
h = pd.read_csv(repo / "data/data_set/main_study/highlights_main.csv")
SIG = ["surprisal_per_word", "max_prob_per_word", "entropy_per_word", "renyi_per_word", "fisher_rao_per_word",
       "glove_top1", "emb_top1", "glove_likely_top3_10pct", "lca_likely_top3_5pct"]
LOW = {"max_prob_per_word"}
run = repo / "data/prob_results/run_dataset_lca"
tables, _ = signals.load_tables(list(passages.index), MODEL_NAME, run / "words", run / "tokens")

rows, V = [], []
for name in passages.index:
    d = np.load(vec_dir / f"{name}.npz", allow_pickle=True)
    text = passages.passage[name]; exprs = list(d["expression"]); starts = d["start"]
    pieces = [(s, s + len(x), x) for s, x in zip(starts, exprs)]
    votes = votes_of_pieces(text, pieces, rated.get(name, pd.Series(dtype=int)).to_dict(),
                            list(h[h.gen_passage_id == name][["annotator_id", "novel_expr"]].astype({"novel_expr": str}).itertuples(index=False, name=None)))
    t = tables[name]; chars = t["char"].to_numpy()
    pct = {k: ((-1 if k in LOW else 1) * pd.to_numeric(t[signals.signal_by_key(k).column], errors="coerce")).rank(pct=True).to_numpy() for k in SIG}
    for (s, e, x), v in zip(pieces, votes):
        inside = (chars >= s) & (chars < e)
        row = {"passage": name, "seed": passages.seed_passage_id[name], "expression": x, "votes": v,
               "rated": (name, x) in rated.index, "words": len(x.split())}
        for k in SIG:
            vals = pct[k][inside]
            row[k] = np.nanmax(vals) if np.isfinite(vals).any() else 0.5
        rows.append(row)
    V.append(d["vectors"])
x = pd.DataFrame(rows); V = np.concatenate(V).astype(np.float32)        # expressions, 2, layers, hidden
LAYERS = list(np.load(vec_dir / f"{passages.index[0]}.npz")["layers"])
S = x[SIG + ["words"]].to_numpy()
test = x.seed.isin(test_seeds).to_numpy()
print(f"{len(x)} expressions ({x.rated.sum()} rated); votes {x.votes.value_counts().sort_index().to_dict()}; "
      f"train {(~test).sum()} / test {test.sum()}", flush=True)


def features(reading, layer, use_signals):
    parts = [] if reading is None else [V[:, reading, LAYERS.index(layer)]]
    if use_signals:
        parts.append(S)
    return np.hstack(parts)


def measures(y, score, label, rated_mask):
    return {"Spearman": spearmanr(score, y)[0], "AUC any": roc_auc_score(y >= 1, score), "AUC 2+": roc_auc_score(y >= 2, score),
            "AUC any, rated only": roc_auc_score(y[rated_mask] >= 1, score[rated_mask]),
            "exact 0-3": np.mean(label == y), "kappa": cohen_kappa_score(y, label, weights="quadratic")}


def make(reading, use_signals, n_components, C, X):
    n_vector = 0 if reading is None else X.shape[1] - (S.shape[1] if use_signals else 0)
    return NoveltyScorer(n_vector=n_vector, n_components=n_components, C=C)


if "--table" in sys.argv:
    from scipy.sparse import vstack
    from sklearn.feature_extraction.text import TfidfVectorizer
    y_all, seeds, rated_all = x.votes.to_numpy(), x.seed.to_numpy(), x.rated.to_numpy()

    def words_fit(tr, te):
        v = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        A, B = v.fit_transform(x.expression.iloc[tr]), v.transform(x.expression.iloc[te]); y = y_all[tr]
        m = LogisticRegression(C=1.0, max_iter=5000).fit(vstack([A, A]), np.r_[np.ones(len(tr)), np.zeros(len(tr))], sample_weight=np.r_[y, 3 - y])
        s_tr, s_te = 3 * m.predict_proba(A)[:, 1], 3 * m.predict_proba(B)[:, 1]
        cuts = np.quantile(s_tr, np.cumsum(np.bincount(y, minlength=4) / len(y))[:3])
        return s_te, np.searchsorted(cuts, s_te, side="right")

    def scorer_fit(features_args, nc, C):
        X = features(*features_args)
        def run(tr, te):
            m = make(features_args[0], features_args[2], nc, C, X).fit(X[tr], y_all[tr])
            return m.predict_score(X[te]), m.predict(X[te])
        return run
    from sklearn.linear_model import LogisticRegression
    MODELS = {"words of the expression only": words_fit,
              "our signals only": scorer_fit((None, None, True), 0, 1.0),
              "Qwen vector only (layer 14, mean)": scorer_fit((0, 14, False), 32, 0.1),
              "Qwen vector + our signals (final)": scorer_fit((0, 14, True), 32, 0.1)}
    tri, tei = np.flatnonzero(~test), np.flatnonzero(test)
    table = []
    for label, run in MODELS.items():
        s = np.zeros(len(tri)); l = np.zeros(len(tri), int)
        for a, b in GroupKFold(5).split(tri, y_all[tri], seeds[tri]):
            s[b], l[b] = run(tri[a], tri[b])
        table.append({"model": label, "evaluated on": "70 training stories (5-fold CV, by pair)", "expressions": len(tri),
                      **measures(y_all[tri], s, l, rated_all[tri]), "always 0 exact": np.mean(y_all[tri] == 0)})
        s, l = run(tri, tei)
        table.append({"model": label, "evaluated on": "30 locked test stories", "expressions": len(tei),
                      **measures(y_all[tei], s, l, rated_all[tei]), "always 0 exact": np.mean(y_all[tei] == 0)})
        print(table[-2]["model"], round(table[-2]["AUC any"], 3), round(table[-1]["AUC any"], 3), flush=True)
    try:
        pd.DataFrame(table).round(3).to_csv(out / "novelty_models_compared.csv", index=False)
    except PermissionError:
        print("novelty_models_compared.csv is open elsewhere: left as it was")
    s, l = words_fit(tri, tei)
    per = x.iloc[tei][["passage", "expression", "rated", "votes"]].rename(columns={"votes": "writers votes"})
    per["writers"] = [str([1] * v + [0] * (3 - v)) for v in per["writers votes"]]
    per["words-only predicted"] = l; per["words-only"] = [str([1] * v + [0] * (3 - v)) for v in l]
    per["words-only score"] = s.round(3); per["difference (predicted - writers)"] = l - per["writers votes"]
    per.to_csv(out / "novelty_words_only_test.csv", index=False, encoding="utf-8-sig")
elif "--test" not in sys.argv:
    tr = ~test; y = x.votes.to_numpy()[tr]; g = x.seed.to_numpy()[tr]; rm = x.rated.to_numpy()[tr]
    configs = [(None, None, True, 0, 1.0)]
    for reading in [0, 1]:
        for layer in LAYERS:
            configs.append((reading, layer, False, 64, 0.1))
            configs.append((reading, layer, True, 64, 0.1))
    if "--tune" in sys.argv:          # around the best of the sweep: mean, layer 14, with signals
        configs = [(0, 14, True, nc, C) for nc in [16, 32, 128, 256] for C in [0.01, 0.1, 1.0]] + [(0, 14, True, 64, 0.01), (0, 14, True, 64, 1.0)]
    results = []
    for reading, layer, use_signals, nc, C in configs:
        X = features(reading, layer, use_signals)[tr]
        score = np.zeros(len(y)); label = np.zeros(len(y), int)
        for a, b in GroupKFold(5).split(X, y, g):
            m = make(reading, use_signals, nc, C, X).fit(X[a], y[a])
            score[b] = m.predict_score(X[b]); label[b] = m.predict(X[b])
        res = {"reading": {None: "-", 0: "mean", 1: "last"}[reading], "layer": layer, "signals": use_signals, "PCA": nc, "C": C,
               **measures(y, score, label, rm)}
        results.append(res); print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in res.items()}, flush=True)
    pd.DataFrame(results).round(3).to_csv(out / "novelty_model_cv.csv", index=False)
else:
    i = sys.argv.index("--test")
    reading = {"mean": 0, "last": 1}[sys.argv[i + 1]]; layer = int(sys.argv[i + 2]); use_signals = sys.argv[i + 3] == "yes"
    nc, C = int(sys.argv[i + 4]), float(sys.argv[i + 5])
    X = features(reading, layer, use_signals); y = x.votes.to_numpy()
    m = make(reading, use_signals, nc, C, X).fit(X[~test], y[~test])
    score, label = m.predict_score(X[test]), m.predict(X[test])
    res = measures(y[test], score, label, x.rated.to_numpy()[test])
    always0 = np.mean(y[test] == 0)
    print("TEST (30 locked stories):", {k: round(v, 3) for k, v in res.items()}, f"| always-0 exact {always0:.0%}")
    xt = x[test].assign(score=score.round(3), predicted=label)
    xt[["passage", "expression", "rated", "votes", "predicted", "score"]].to_csv(out / "novelty_model_test.csv", index=False)
    story = xt.groupby("passage").agg(writers=("votes", "mean"), ours=("score", "mean"))
    print(f"per story (mean votes vs mean score): Spearman {spearmanr(story.writers, story.ours)[0]:.2f}")
    print("confusion (rows = writers 0-3, columns = predicted 0-3):\n", pd.crosstab(xt.votes, xt.predicted))
    json.dump({p: votes_format(g.expression, g.predicted) for p, g in xt.groupby("passage")},
              open(out / "novelty_model_test_votes.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
