"""Find the writers' novel expressions automatically, no story score.
Each measured word gets, per signal, its percentile inside its own story (0-1). An expression's value for a signal
is the highest percentile among its measured words. Target: novel = at least half the raters said novel.
Tested: each signal alone, two-signal rules (min of the two percentiles = both high), and a logistic regression on
all of them, trained on some stories and tested on the others (5 folds by story).
argv: repo, output csv of every expression with its values and the model's probability"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import GroupKFold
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
KEYS = ["surprisal_per_word", "max_prob_per_word", "entropy_per_word", "renyi_per_word", "fisher_rao_per_word",
        "glove_top1", "emb_top1", "glove_likely_top3_10pct", "lca_likely_top3_5pct"]
LOW_IS_NOVEL = {"max_prob_per_word"}          # a low top probability = the model was unsure

rows = []
for name in names:
    t = tables[name].reset_index(drop=True)
    pct = {}
    for key in KEYS:
        v = pd.to_numeric(t[signals.signal_by_key(key).column], errors="coerce")
        pct[key] = (-v if key in LOW_IS_NOVEL else v).rank(pct=True).to_numpy()
    excess = pd.to_numeric(t["surprisal"], errors="coerce") - pd.to_numeric(t["entropy"], errors="coerce")
    pct["excess_surprise"] = excess.rank(pct=True).to_numpy()   # surprisal beyond what the model expected
    chars, text, words = t["char"].to_numpy(), passages[name], t["word"].astype(str).to_numpy()
    for expression, share in e[e.gen_passage_id == name][["expression", "share"]].itertuples(index=False):
        start = text.find(expression)
        inside = np.flatnonzero((chars >= start) & (chars < start + len(expression)))
        if not len(inside):
            continue
        row = {"passage": name, "expression": expression, "share": share, "novel": share >= 0.5, "measured words": len(inside)}
        for key, p in pct.items():
            values = p[inside]
            row[key] = np.nanmax(values) if np.isfinite(values).any() else np.nan
            if key == "excess_surprise" and np.isfinite(values).any():
                row["peak word"] = words[inside[np.nanargmax(values)]]
        rows.append(row)
x = pd.DataFrame(rows).fillna({k: 0.5 for k in list(pct)})
FEATURES = list(pct)
print(f"{len(x)} expressions with a measured word, {x.novel.sum()} novel ({x.novel.mean():.1%}) in {x.passage.nunique()} stories")


def report(label, value):
    auc = roc_auc_score(x.novel, value); ap = average_precision_score(x.novel, value)
    # top 2 expressions per story by this value: how many are novel
    top = x.assign(v=value).sort_values("v", ascending=False).groupby("passage").head(2)
    print(f"  {label:44} AUC {auc:.2f}  avg precision {ap:.3f}  top-2 per story novel {top.novel.mean():5.1%}")


print("chance: AUC 0.50, avg precision and top-2 = the novel share above")
report("number of measured words (length only)", x["measured words"])
print("one signal")
for key in FEATURES:
    report(key, x[key])
print("two signals, both high (the lower percentile of the two)")
for a in ["surprisal_per_word", "excess_surprise"]:
    for b in ["entropy_per_word", "glove_top1", "emb_top1", "glove_likely_top3_10pct"]:
        report(f"{a} & {b}", np.minimum(x[a], x[b]) if b != "entropy_per_word" else np.minimum(x[a], 1 - x[b]))
print("logistic regression on all signals + length, tested on stories it did not see")
prob = np.zeros(len(x))
for train, test in GroupKFold(5).split(x, x.novel, x.passage):
    model = LogisticRegression(max_iter=2000, class_weight="balanced").fit(x.iloc[train][FEATURES + ["measured words"]], x.novel.iloc[train])
    prob[test] = model.predict_proba(x.iloc[test][FEATURES + ["measured words"]])[:, 1]
report("all signals + length", prob)
model = LogisticRegression(max_iter=2000, class_weight="balanced").fit(x[FEATURES + ["measured words"]], x.novel)
print("  weights (all data):", {k: round(w, 2) for k, w in zip(FEATURES + ["measured words"], model.coef_[0])})
x["model probability"] = prob.round(3)
x.to_csv(sys.argv[2], index=False)

for name in ["13191_human", "11549_human", "11660_claude"]:
    s = x[x.passage == name].sort_values("model probability", ascending=False).head(5)
    print(f"\n{name}: the model's top 5 (writers' share, peak word)")
    for _, row in s.iterrows():
        print(f"  {row['model probability']:.2f}  share {row.share:.2f}  [{row['peak word']}]  {row.expression[:90]}")
