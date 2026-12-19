import sys, pickle
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
repo = Path(sys.argv[1]); d = pickle.load(open(sys.argv[2], "rb"))
r = pd.concat([pd.read_csv(repo / "data/data_set/main_study/ratings_main.csv"), pd.read_csv(repo / "data/data_set/frontier_study/ratings_frontier.csv")])
e = r.groupby(["gen_passage_id", "expression"]).agg(votes=("novel", "sum"), raters=("annotator_id", "nunique")).reset_index()
e["share"] = e.votes / e.raters
novel = e.groupby("gen_passage_id").share.mean().reindex(d["ds_names"]).to_numpy()
source = np.array([n.split("_")[1] for n in d["ds_names"]])
human = source == "human"
kinds = np.array(d["kinds"])
print(f"{'signal':26} medoids (factual / creative)")
for key, x in d["results"].items():
    print(f"{key:26} {x['medoids']['factual']} / {x['medoids']['creative']}")
print()
print(f"{'signal':26} {'refs right':>10} {'ds >50':>7} {'ds score min/med/max':>22} {'refs F med / C med':>20} {'rho all':>8} {'p':>6} {'rho human':>9}")
votes = {}
for key, x in d["results"].items():
    ds = np.array(x["ds_scores"]); ref = np.array(x["ref_scores"])
    right = ((ref > 50) == (kinds == "creative")).sum()
    rho, p = spearmanr(ds, novel); rh, _ = spearmanr(ds[human], novel[human])
    votes[key] = ds > 50
    print(f"{key:26} {right:>6}/{len(ref)} {(ds > 50).sum():>4}/110 {ds.min():7.0f}{np.median(ds):7.0f}{ds.max():7.0f}"
          f" {np.median(ref[kinds=='factual']):9.0f} / {np.median(ref[kinds=='creative']):5.0f} {rho:8.2f} {p:6.3f} {rh:9.2f}")
v = np.array(list(votes.values())).sum(axis=0)
print("\nmajority of 6 says creative:", (v >= 4).sum(), "/110;  votes per passage:", pd.Series(v).value_counts().sort_index().to_dict())
rho, p = spearmanr(v, novel); print(f"number of signals saying creative vs writers: rho {rho:.2f} p {p:.3f}")
print("writers' novel share: human", novel[human].mean().round(3), "AI", novel[~human].mean().round(3))
