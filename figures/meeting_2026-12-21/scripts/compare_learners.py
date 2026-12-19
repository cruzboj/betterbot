"""Main study only. Lock 15 of the 50 story pairs (seed + its model continuation) away as the test set, then compare
sklearn learners for the 0-3 novel-vote count on the 35 training pairs (5-fold, split by pair).
Features (already computed): per expression, the in-story percentile of its highest word for each signal + length.
Learners:
  regression     Ridge / gradient boosting on the vote count
  multi-class    logistic regression, 4 classes 0-3
  binomial       each writer is a yes/no: every expression becomes two weighted rows (yes x votes, no x 3-votes),
                 a classifier learns P(one writer says novel), score = 3P
0-3 from a continuous score: cut points chosen on the training folds to match the training vote spread.
argv: repo, test-pairs csv to write"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, cohen_kappa_score
repo = Path(sys.argv[1])
p = pd.read_csv(repo / "data/data_set/main_study/passages_main.csv")
seeds = np.sort(p.seed_passage_id.unique())
test_seeds = np.random.default_rng(2026).choice(seeds, 15, replace=False)
pd.DataFrame({"seed_passage_id": np.sort(test_seeds)}).to_csv(sys.argv[2], index=False)
seed_of = p.set_index("gen_passage_id").seed_passage_id

x = pd.read_csv(repo / "figures/meeting_2026-12-21/tables/novel_expressions_found.csv")
x = x[x.passage.isin(seed_of.index)].copy()                 # main study only
r = pd.read_csv(repo / "data/data_set/main_study/ratings_main.csv")
votes = r.groupby(["gen_passage_id", "expression"]).novel.sum()
x["votes"] = [votes[(a, b)] for a, b in zip(x.passage, x.expression)]
x["seed"] = x.passage.map(seed_of)
train = x[~x.seed.isin(test_seeds)].reset_index(drop=True)
print(f"train: {train.passage.nunique()} stories, {len(train)} expressions, votes {train.votes.value_counts().sort_index().to_dict()}; "
      f"test locked: {x.seed.isin(test_seeds).sum()} expressions in {x[x.seed.isin(test_seeds)].passage.nunique()} stories")
F = ["surprisal_per_word", "max_prob_per_word", "entropy_per_word", "renyi_per_word", "fisher_rao_per_word",
     "glove_top1", "emb_top1", "glove_likely_top3_10pct", "lca_likely_top3_5pct", "excess_surprise", "measured words"]
X, y, groups = train[F].to_numpy(), train.votes.to_numpy(), train.seed.to_numpy()


def binomial_rows(X, y):
    """Each expression twice: label 1 weighted by its yes votes, label 0 by its no votes."""
    return np.vstack([X, X]), np.r_[np.ones(len(y)), np.zeros(len(y))], np.r_[y, 3 - y]


def cut_points(score, y):
    """Thresholds so the predicted 0-3 spread matches the training vote spread."""
    shares = np.cumsum(np.bincount(y, minlength=4) / len(y))[:3]
    return np.quantile(score, shares)


LEARNERS = {
    "Ridge regression": lambda: make_pipeline(StandardScaler(), Ridge(1.0)),
    "boosting regression (Poisson)": lambda: HistGradientBoostingRegressor(loss="poisson", max_depth=3, learning_rate=0.05, max_iter=200),
    "logistic 4 classes": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced")),
    "binomial logistic": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)),
    "binomial boosting": lambda: HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200),
}
print(f"{'learner':32} {'Spearman':>8} {'AUC any':>8} {'AUC 2+':>7} {'exact 0-3':>9} {'kappa':>6}")
for name, make in LEARNERS.items():
    score = np.zeros(len(y)); label = np.zeros(len(y), int)
    for tr, te in GroupKFold(5).split(X, y, groups):
        m = make()
        if name.startswith("binomial"):
            Xb, yb, wb = binomial_rows(X[tr], y[tr])
            m.fit(Xb, yb, **({"logisticregression__sample_weight": wb} if "logistic" in name else {"sample_weight": wb}))
            s_tr, s_te = 3 * m.predict_proba(X[tr])[:, 1], 3 * m.predict_proba(X[te])[:, 1]
        elif "4 classes" in name:
            m.fit(X[tr], y[tr])
            s_tr, s_te = m.predict_proba(X[tr]) @ np.arange(4), m.predict_proba(X[te]) @ np.arange(4)
        else:
            m.fit(X[tr], y[tr]); s_tr, s_te = m.predict(X[tr]), m.predict(X[te])
        score[te] = s_te
        label[te] = np.searchsorted(cut_points(s_tr, y[tr]), s_te, side="right")
    print(f"{name:32} {spearmanr(score, y)[0]:8.2f} {roc_auc_score(y >= 1, score):8.2f} {roc_auc_score(y >= 2, score):7.2f} "
          f"{np.mean(label == y):9.0%} {cohen_kappa_score(y, label, weights='quadratic'):6.2f}")
print(f"{'always 0':32} {'':8} {'':8} {'':7} {np.mean(y == 0):9.0%} {0:6.2f}")
