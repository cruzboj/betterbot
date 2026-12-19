"""Word-signal curves (one point per measured noun/verb) with the writers' novel expressions marked, and the
per-story spike check (does a novel expression reach a higher peak than the same story's unmarked ones?).
argv: repo, comma list of stories to draw, output folder for figures, stats csv"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
repo = Path(sys.argv[1]); sys.path.insert(0, str(repo))
from src.tools import signals
from config.qwen_config import MODEL_NAME
run = repo / "data/prob_results/run_dataset_lca"
passages = pd.concat([pd.read_csv(repo / "data/data_set/main_study/passages_main.csv"),
                      pd.read_csv(repo / "data/data_set/frontier_study/passages_frontier.csv")]).set_index("gen_passage_id").passage
r = pd.concat([pd.read_csv(repo / "data/data_set/main_study/ratings_main.csv"), pd.read_csv(repo / "data/data_set/frontier_study/ratings_frontier.csv")])
e = r.groupby(["gen_passage_id", "expression"]).agg(votes=("novel", "sum"), raters=("annotator_id", "nunique")).reset_index()
e["share"] = e.votes / e.raters
names = [n for n in passages.index if (run / "words" / f"{n}.csv").exists() and (run / "tokens" / f"{n}.csv").exists()]
word_tables, _ = signals.load_tables(names, MODEL_NAME, run / "words", run / "tokens")
KEYS = ["surprisal_per_word", "emb_top1", "glove_top1", "glove_likely_top3_10pct", "lca_likely_top3_5pct", "fisher_rao_per_word"]


def expressions_of(name):
    text = passages[name]
    for expression, share in e[e.gen_passage_id == name][["expression", "share"]].itertuples(index=False):
        start = text.find(expression)
        yield expression, share, start, start + len(expression)


rows = []
for name in names:
    table = word_tables[name]
    for expression, share, start, end in expressions_of(name):
        inside = table[(table["char"] >= start) & (table["char"] < end)]
        row = {"passage": name, "expression": expression, "novel share": share, "measured words": len(inside)}
        for key in KEYS:
            values = inside[signals.signal_by_key(key).column].dropna()
            row[key] = values.max() if len(values) else np.nan
        rows.append(row)
stats = pd.DataFrame(rows); stats.to_csv(sys.argv[4], index=False)
print(f"{len(names)} stories read so far")
for key in KEYS:
    wins = pairs = 0; stories = []
    for name, group in stats.dropna(subset=[key]).groupby("passage"):
        novel = group[group["novel share"] >= 0.5]; plain = group[group["novel share"] == 0]
        story = []
        for _, n in novel.iterrows():
            same = plain[plain["measured words"] == n["measured words"]][key].to_numpy()  # same number of measured words
            wins += (n[key] > same).sum() + (n[key] == same).sum() / 2; pairs += len(same)
            if len(same): story.append(((n[key] > same).sum() + (n[key] == same).sum() / 2) / len(same))
        if story: stories.append(np.mean(story))
    if pairs:
        print(f"  {key:26} novel peak higher in {wins / pairs:.0%} of {pairs} pairs (same number of measured words); "
              f"stories mostly higher {np.sum(np.array(stories) > .5)}/{len(stories)}")

out = Path(sys.argv[3])
draw = [n for n in sys.argv[2].split(",") if n in names]
for key in ["surprisal_per_word", "emb_top1", "glove_top1"]:
    if not draw:
        break
    column = signals.signal_by_key(key).column
    fig, axes = plt.subplots(len(draw), 1, figsize=(14, 2.6 * len(draw)), sharey=True, squeeze=False)
    for ax, name in zip(axes[:, 0], draw):
        table = word_tables[name].reset_index(drop=True)
        chars = table["char"].to_numpy()
        for expression, share, start, end in expressions_of(name):
            inside = np.flatnonzero((chars >= start) & (chars < end))
            if share > 0 and len(inside):
                ax.axvspan(inside[0] - .5, inside[-1] + .5, color="tab:orange", alpha=0.15 + 0.6 * share, lw=0)
        ax.plot(table[column].to_numpy(dtype=float), color="black", lw=0.8, marker=".", ms=3)
        ax.set_title(f"{name}: writers marked {e[e.gen_passage_id == name].share.mean():.0%} of its expressions novel", loc="left", fontsize=10)
        ax.set_xlim(-1, len(table)); ax.set_ylabel(key)
    axes[-1, 0].set_xlabel("measured noun/verb, in reading order")
    fig.suptitle(f"{signals.signal_by_key(key).name} over each story; orange = expressions the writers marked novel", fontsize=11)
    fig.tight_layout(); fig.savefig(out / f"word_curves_{key}.png", dpi=130); plt.close(fig)
