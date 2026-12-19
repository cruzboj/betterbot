"""Length-free story scores from spikes that two signals share, compared with the writers' 0-4 put on 50-100.
A spike = a word in its own story's top 10% for that signal (so a long story is not favoured).
Scores (each a share of spikes, or a percentile, never per word of text):
  confident surprise = of the story's surprisal spikes, the share where entropy is below the story's median
                       (the model was sure, and the writer still went elsewhere)
  surprise + <meaning> = of the surprisal spikes, the share that are also spikes of GloVe / embedding distance
  excess surprise p90 = the story's 90th percentile of surprisal - entropy (entropy = the surprisal the model expected)
argv: repo, output csv, old scores csv (dataset_scores_0_4.csv) to compare the old scores the same way"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr, rankdata
repo = Path(sys.argv[1]); sys.path.insert(0, str(repo))
from src.tools import signals
from config.qwen_config import MODEL_NAME
run = repo / "data/prob_results/run_dataset_lca"
passages = pd.concat([pd.read_csv(repo / "data/data_set/main_study/passages_main.csv"),
                      pd.read_csv(repo / "data/data_set/frontier_study/passages_frontier.csv")]).set_index("gen_passage_id").passage
r = pd.concat([pd.read_csv(repo / "data/data_set/main_study/ratings_main.csv"), pd.read_csv(repo / "data/data_set/frontier_study/ratings_frontier.csv")])
e = r.groupby(["gen_passage_id", "expression"]).agg(votes=("novel", "sum"), raters=("annotator_id", "nunique")).reset_index()
e["share"] = e.votes / e.raters
names = [n for n in passages.index if (run / "words" / f"{n}.csv").exists()]
tables, _ = signals.load_tables(names, MODEL_NAME, run / "words", run / "tokens")
MEANING = ["glove_top1", "emb_top1", "glove_likely_top3_10pct"]
TOP = 0.90


def spikes(values):
    """True where a word is in the story's own top 10% (NaN never a spike)."""
    values = pd.to_numeric(values, errors="coerce")
    return (values >= values.quantile(TOP)).to_numpy()


def score_50_100(values):
    values = np.asarray(values, dtype=float)
    return 50 + 50 * (values - values.min()) / (values.max() - values.min())


def groups_0_4(values):
    return np.minimum(4, ((rankdata(values) - 1) / len(values) * 5).astype(int))


rows, words = [], []
for name in names:
    t = tables[name].reset_index(drop=True)
    surprisal = pd.to_numeric(t["surprisal"], errors="coerce"); entropy = pd.to_numeric(t["entropy"], errors="coerce")
    surprise = spikes(surprisal)
    confident = (entropy < entropy.median()).to_numpy()
    row = {"passage": name, "measured words": len(t), "confident surprise": confident[surprise].mean(),
           "excess surprise p90": (surprisal - entropy).quantile(TOP)}
    joint = {"confident surprise": surprise & confident}
    for key in MEANING:
        meaning = spikes(t[signals.signal_by_key(key).column])
        row[f"surprise + {key}"] = meaning[surprise].mean(); joint[f"surprise + {key}"] = surprise & meaning
    rows.append(row)
    # per word: is the word inside an expression the writers marked novel (share >= 0.5) or one nobody marked?
    chars = t["char"].to_numpy(); text = passages[name]
    for expression, share in e[e.gen_passage_id == name][["expression", "share"]].itertuples(index=False):
        start = text.find(expression)
        inside = (chars >= start) & (chars < start + len(expression))
        if share >= 0.5 or share == 0:
            for i in np.flatnonzero(inside):
                words.append({"novel": share >= 0.5, "surprisal spike": surprise[i], **{k: v[i] for k, v in joint.items()}})

scores = pd.DataFrame(rows).set_index("passage")
writers = e.groupby("gen_passage_id").share.mean().reindex(scores.index).to_numpy()
w04 = groups_0_4(writers); w50 = 50 + 12.5 * w04          # writers' 0-4 put on 50-100: 50, 62.5, 75, 87.5, 100
scores["writers novel share"] = writers.round(3); scores["writers 0-4"] = w04; scores["writers 50-100"] = w50

old = pd.read_csv(sys.argv[3]).set_index("passage").reindex(scores.index)
compare = {k: scores[k].to_numpy() for k in ["confident surprise", "excess surprise p90"] + [f"surprise + {k}" for k in MEANING]}
compare.update({f"old medoid {c.split(' 50-100')[0]}": old[c].to_numpy() for c in old.columns if c.endswith("50-100")})
rng = np.random.default_rng(0)
print(f"{len(scores)} stories.  ours on 50-100 (least to most), writers' 0-4 as 50/62.5/75/87.5/100")
print(f"{'score':38} {'Spearman':>8} {'gap':>6} {'chance gap':>14} {'vs length':>9}")
for key, values in compare.items():
    ours = score_50_100(values); gap = np.mean(abs(ours - w50))
    chance = [np.mean(abs(rng.permutation(ours) - w50)) for _ in range(2000)]
    scores[f"{key} 50-100"] = ours.round(1)
    print(f"{key:38} {spearmanr(ours, writers)[0]:8.2f} {gap:6.1f} {np.mean(chance):6.1f} (5%: {np.quantile(chance, .05):4.1f}) "
          f"{spearmanr(values, scores['measured words'])[0]:9.2f}")
scores.to_csv(sys.argv[2])

w = pd.DataFrame(words)
print(f"\nper word ({w.novel.sum()} words in novel expressions, {(~w.novel).sum()} in unmarked ones): how often each is a spike")
for k in ["surprisal spike"] + list(joint):
    a, b = w[w.novel][k].mean(), w[~w.novel][k].mean()
    print(f"  {k:38} novel {a:5.1%}  unmarked {b:5.1%}  ({a / b:.1f}x)")
