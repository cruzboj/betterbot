"""Eran's method at the expression level: each rated expression's own piece of curve (the expression's tokens plus
CONTEXT tokens before it, raw values), DTW to two medoids, ratio d_plain / (d_plain + d_novel) -> 0-1 (0.5 = flip).
Medoids two ways:
  (a) references: medoid of random windows from the factual references vs from the creative references
  (b) writers: medoid of the novel expressions' windows vs the unmarked ones', leave-one-story-out
Then per story: share of its expressions called novel (ratio > 0.5), compared with the writers' share.
argv: repo"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from tslearn.metrics import cdist_dtw
repo = Path(sys.argv[1]); sys.path.insert(0, str(repo))
from src.tools import signals
from config import paths
CONTEXT = 10
SIGNALS = ["surprisal", "entropy", "max_prob", "renyi"]
rng = np.random.default_rng(0)
passages = pd.concat([pd.read_csv(repo / "data/data_set/main_study/passages_main.csv"),
                      pd.read_csv(repo / "data/data_set/frontier_study/passages_frontier.csv")]).set_index("gen_passage_id").passage
r = pd.concat([pd.read_csv(repo / "data/data_set/main_study/ratings_main.csv"), pd.read_csv(repo / "data/data_set/frontier_study/ratings_frontier.csv")])
e = r.groupby(["gen_passage_id", "expression"]).agg(votes=("novel", "sum"), raters=("annotator_id", "nunique")).reset_index()
e["share"] = e.votes / e.raters
tok_dir = repo / "data/prob_results/run_dataset_lca/tokens"

rows, windows = [], {s: [] for s in SIGNALS}
for name in passages.index:
    t = pd.read_csv(tok_dir / f"{name}.csv")
    text = passages[name]
    if t.char_end.max() > len(text) + 5:
        text = text.replace("\n", "\r\n")
    vals = {s: pd.to_numeric(t[s], errors="coerce").to_numpy() for s in SIGNALS}
    for expression, share in e[e.gen_passage_id == name][["expression", "share"]].itertuples(index=False):
        s = text.find(expression)
        idx = np.flatnonzero((t.char_end.to_numpy() > s) & (t.char_start.to_numpy() < s + len(expression)))
        if s < 0 or not len(idx):
            continue
        lo = max(1, idx[0] - CONTEXT)                          # token 0 has no value
        rows.append({"passage": name, "share": share, "novel": share >= 0.5, "tokens": len(idx)})
        for sig in SIGNALS:
            w = vals[sig][lo: idx[-1] + 1]
            windows[sig].append(np.nan_to_num(w, nan=np.nanmedian(w))[:, None])
x = pd.DataFrame(rows)
print(f"{len(x)} expressions, {x.novel.sum()} novel; window = expression + {CONTEXT} tokens before")

# reference windows: random spans, same length spread as the expressions'
ref_names = signals.dataset_names(); kinds = signals.kinds_of(ref_names)
ref_w = {s: [] for s in SIGNALS}; ref_k = []
lengths = [len(w) for w in windows[SIGNALS[0]]]
for name, kind in zip(ref_names, kinds):
    t = pd.read_csv(paths.PROB_RUN_TOKENS_DIR / f"{name}.csv")
    for _ in range(8):
        n = int(rng.choice(lengths)); start = int(rng.integers(1, max(2, len(t) - n)))
        ref_k.append(kind)
        for sig in SIGNALS:
            w = pd.to_numeric(t[sig], errors="coerce").to_numpy()[start:start + n]
            ref_w[sig].append(np.nan_to_num(w, nan=np.nanmedian(w))[:, None])
ref_k = np.array(ref_k)


def medoid(d):
    return int(np.argmin(d.sum(axis=1)))


def ratio(d_plain, d_novel):
    return d_plain / (d_plain + d_novel + 1e-12)


writers = e.groupby("gen_passage_id").share.mean()
votes = []
for sig in SIGNALS:
    W = windows[sig]
    # (a) references
    R = ref_w[sig]
    dr = cdist_dtw(R, R)
    f = [R[i] for i in np.flatnonzero(ref_k == "factual")][medoid(dr[np.ix_(ref_k == "factual", ref_k == "factual")])]
    c = [R[i] for i in np.flatnonzero(ref_k == "creative")][medoid(dr[np.ix_(ref_k == "creative", ref_k == "creative")])]
    da = cdist_dtw(W, [f, c])
    ra = ratio(da[:, 0], da[:, 1])
    # (b) writers, leave-one-story-out
    D = cdist_dtw(W, W)
    rb = np.zeros(len(x))
    for name in x.passage.unique():
        out = (x.passage == name).to_numpy()
        nov = np.flatnonzero(x.novel.to_numpy() & ~out); pla = np.flatnonzero(~x.novel.to_numpy() & ~out)
        mn = nov[medoid(D[np.ix_(nov, nov)])]; mp = pla[medoid(D[np.ix_(pla, pla)])]
        rb[out] = ratio(D[out, mp], D[out, mn])
    x[f"{sig} refs"] = ra; x[f"{sig} writers"] = rb
    for label, rr in [("refs (creative medoid = novel)", ra), ("writers (leave story out)", rb)]:
        called = rr > 0.5
        story = x.assign(c=called).groupby("passage").c.mean()
        print(f"{sig:10} {label:32} AUC {roc_auc_score(x.novel, rr):.2f}  called novel {called.mean():5.1%}  "
              f"story share vs writers Spearman {spearmanr(story, writers.reindex(story.index))[0]:.2f}")
    votes.append(rb > 0.5)
v = np.mean(votes, axis=0)
story = x.assign(v=v > 0.5).groupby("passage").v.mean()
print(f"majority of {len(SIGNALS)} (writers medoids): AUC {roc_auc_score(x.novel, v):.2f}, called novel {(v > .5).mean():.1%}, "
      f"story Spearman {spearmanr(story, writers.reindex(story.index))[0]:.2f}")
