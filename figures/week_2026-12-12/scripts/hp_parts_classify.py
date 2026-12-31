"""Classify the 35 Harry Potter excerpts with the 3 saved classifiers; one row per excerpt, one figure."""
import os, sys, warnings
from pathlib import Path
os.environ.setdefault("HF_HUB_OFFLINE", "1"); warnings.filterwarnings("ignore")
REPO = Path(sys.argv[1]); sys.path[:0] = [str(REPO)]; os.chdir(REPO)
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from config.paths import CLASSIFIER_PATHS, PROB_RESULTS_DIR, TEXT_INPUTS_DIR
from config.qwen_config import MODEL_NAME
from src.tools.classifier import classify, load_classifier
from src.tools.creativity import creativity_ratio, score_100
from src.tools.signals import curves_of, load_tables, signal_by_key

RUN = PROB_RESULTS_DIR / "run_hp_parts"
names = sorted(p.stem for p in (RUN / "words").glob("creative_hp*_p*.csv"))
words, tokens = load_tables(names, MODEL_NAME, RUN / "words", RUN / "tokens")
classifiers = [load_classifier(path) for path in CLASSIFIER_PATHS]

rows = []
for name in names:
    book, part = name.split("_")[1][2:], name.split("_p")[-1]
    row = {"excerpt": name, "book": int(book), "part (% into book)": int(part)}
    for rank, clf in enumerate(classifiers, 1):
        curves = {key: curves_of(signal_by_key(key), [name], words, tokens)[0] for key in clf["signals"]}
        result = classify(clf, curves)
        ratio = creativity_ratio(result["to factual medoid"], result["to creative medoid"])
        row[f"score top{rank}"] = round(score_100([ratio], clf["human ratios"])[0], 1)
        row[f"label top{rank}"] = result["label"]
    rows.append(row)
table = pd.DataFrame(rows)

# the current reference excerpts (uncleaned middle of each book) as scored last week
old = pd.read_csv(REPO / "data/summary_results/week_2026-12-05/scores.csv").set_index("text")
out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
table.to_csv(out / "hp_parts_scores.csv", index=False)

per_book = []
for book, group in table.groupby("book"):
    r = {"book": book}
    for rank in (1, 2, 3):
        s = group[f"score top{rank}"]
        r[f"top{rank}: lowest-highest"] = f"{s.min():.0f}-{s.max():.0f}"
        r[f"top{rank}: creative of 5"] = int((group[f"label top{rank}"] == "creative").sum())
        r[f"top{rank}: old reference"] = round(old.loc[f"creative_hp{book}", f"score top{rank}"], 0)
    per_book.append(r)
per_book = pd.DataFrame(per_book)
per_book.to_csv(out / "hp_parts_per_book.csv", index=False)

fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
for rank, ax in enumerate(axes, 1):
    ax.axhline(50, color="#999999", lw=1, ls="--")
    ax.scatter(table["book"], table[f"score top{rank}"], s=40, color="#5b6abf", zorder=3, label="cleaned excerpt (5 per book)")
    ax.scatter(per_book["book"], per_book[f"top{rank}: old reference"], s=70, marker="x", color="#222222", zorder=4,
               label="current reference (middle, not cleaned)")
    ax.set_title(f"classifier top {rank}", fontsize=10)
    ax.set_xlabel("book"); ax.set_xticks(range(1, 8))
    for side in ("top", "right"): ax.spines[side].set_visible(False)
axes[0].set_ylabel("creativity score (50 = where the label flips)")
axes[0].legend(frameon=False, fontsize=8, loc="lower left")
fig.suptitle("Creativity score of 5 excerpts from each Harry Potter book, by classifier")
fig.tight_layout(); fig.savefig(out / "hp_parts_scores.png", dpi=150)
pd.set_option("display.width", 250)
print(per_book.to_string(index=False)); print(); print(table.to_string(index=False))
