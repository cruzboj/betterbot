"""All 110 stories are creative: each signal's ratio is stretched over the stories to 50 (least) - 100 (most),
then both our score and the writers' share of novel votes are put on 0-4 by rank (5 equal groups) and compared."""
import sys, pickle
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr, rankdata
repo = Path(sys.argv[1]); d = pickle.load(open(sys.argv[2], "rb")); out = Path(sys.argv[3])
r = pd.concat([pd.read_csv(repo / "data/data_set/main_study/ratings_main.csv"), pd.read_csv(repo / "data/data_set/frontier_study/ratings_frontier.csv")])
e = r.groupby(["gen_passage_id", "expression"]).agg(votes=("novel", "sum"), raters=("annotator_id", "nunique")).reset_index()
e["share"] = e.votes / e.raters
names = d["ds_names"]
writers = e.groupby("gen_passage_id").share.mean().reindex(names).to_numpy()


def score_50_100(values):
    values = np.asarray(values)
    return 50 + 50 * (values - values.min()) / (values.max() - values.min())


def groups_0_4(values):
    """0-4 by rank: the lowest fifth -> 0 ... the highest fifth -> 4 (ties share the average rank)."""
    return np.minimum(4, ((rankdata(values) - 1) / len(values) * 5).astype(int))


w04 = groups_0_4(writers)
table = pd.DataFrame({"passage": names, "writers novel share": writers.round(3), "writers 0-4": w04})
print(f"{'signal':26} {'Spearman':>8} {'same 0-4':>9} {'within 1':>9}   (chance: 20% same, 52% within 1)")
ours04 = []
for key, x in d["results"].items():
    s = score_50_100(x["ds_ratios"]); g = groups_0_4(s); ours04.append(g)
    table[f"{key} 50-100"] = s.round(1); table[f"{key} 0-4"] = g
    print(f"{key:26} {spearmanr(s, writers)[0]:8.2f} {np.mean(g == w04):9.0%} {np.mean(abs(g - w04) <= 1):9.0%}")
vote = np.median(np.array(ours04), axis=0)            # the 0-4 most signals agree on (median of the 6)
table["6 signals vote 0-4"] = vote
print(f"{'vote of the 6 (median 0-4)':26} {spearmanr(vote, writers)[0]:8.2f} {np.mean(np.round(vote) == w04):9.0%} {np.mean(abs(vote - w04) <= 1):9.0%}")
# chance levels by shuffling
rng = np.random.default_rng(0); same = [np.mean(rng.permutation(w04) == w04) for _ in range(2000)]
near = [np.mean(abs(rng.permutation(w04) - w04) <= 1) for _ in range(2000)]
print(f"chance (shuffled): same {np.mean(same):.0%} (95% up to {np.quantile(same, .95):.0%}), within 1 {np.mean(near):.0%} (95% up to {np.quantile(near, .95):.0%})")
print("\nwriters 0-4 groups, novel share range:", {k: (round(writers[w04 == k].min(), 3), round(writers[w04 == k].max(), 3)) for k in range(5)})
table.to_csv(out, index=False)
