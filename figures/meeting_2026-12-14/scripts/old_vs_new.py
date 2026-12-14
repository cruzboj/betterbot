"""Figures 1-3 and the old-against-new tables. Texts the model seems to know by heart are left out, except on the left
of figures 1 and 2: there all 60 reference texts of the last meeting are used, so the old counts are the ones shown then.
Run from the repo root, after old_scores_new_texts.py: python figures/meeting_2026-12-14/scripts/old_vs_new.py"""
import sys
from pathlib import Path

sys.path.insert(0, ".")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from nltk.corpus import stopwords

from config.paths import (PROB_RUN2_TOKENS_DIR, PROB_RUN2_WORDS_DIR, PROB_RUN_TOKENS_DIR, PROB_RUN_WORDS_DIR,
                          SCORE_TABLES_DIR)
from src.tools.creativity import score_100
from src.tools.creativity_figures import plot_human_scores
from src.tools.genre import style_word_table
from src.tools.vector import kinds_of, read_tables, summary_vectors, verb_shares
from src.tools.vector_classifier import leave_one_out, log_odds, probability_creative, train

FOLDER = Path(__file__).parents[1]
COLORS = {"factual": "#2a78d6", "creative": "#eb6834"}
OLD = ["old top 1", "old top 2", "old top 3"]
GROUPS = {"references": "reference texts", "new texts": "new texts"}

# one row per text: the new score and the three old ones
scores = pd.read_csv(SCORE_TABLES_DIR / "vector_scores.csv")
every_text = scores[scores["group"].isin(GROUPS)]
old_references = pd.read_csv(SCORE_TABLES_DIR / "scores.csv").query("group == 'human'").pivot(index="text", columns="classifier", values="score")
old_new = pd.read_csv(FOLDER / "tables" / "old_scores_new_texts.csv").pivot(index="text", columns="classifier", values="old")
old_references.columns = old_new.columns = OLD
texts = every_text.set_index("text")[["group", "kind", "score", "known by heart"]].rename(columns={"score": "new"})
texts = texts.join(pd.concat([old_references, old_new]))
assert texts[OLD].notna().all().all()
texts = texts[~texts["known by heart"]].drop(columns="known by heart")
texts.round(1).to_csv(FOLDER / "tables" / "old_vs_new_per_text.csv")

rows = []
for score in ["new"] + OLD:
    right = (texts[score] >= 50) == (texts["kind"] == "creative")
    row = {"score": score}
    for group in GROUPS:
        for kind in COLORS:
            chosen = (texts["group"] == group) & (texts["kind"] == kind)
            row[f"{group}, {kind} right"] = f"{right[chosen].sum()}/{chosen.sum()}"
        chosen = texts["group"] == group
        row[f"{group} right"], row[f"{group} of"] = right[chosen].sum(), chosen.sum()
    rows.append(row)
summary = pd.DataFrame(rows).set_index("score")
summary.to_csv(FOLDER / "tables" / "old_vs_new_summary.csv")
print(summary.T.to_string())

STYLE_WORDS = sorted(set(stopwords.words("english")))


def vectors_of(tokens_dir, words_dir, names):
    token_tables = read_tables(tokens_dir, names)
    numbers = summary_vectors(token_tables)
    numbers["verb_share"] = verb_shares(read_tables(words_dir, names))
    return numbers.join(style_word_table(token_tables, STYLE_WORDS))


# 1: how many labels are right. Left: the 60 reference texts of the last meeting, each labelled without itself
all_60 = list(old_references.index)
new_on_60 = leave_one_out(vectors_of(PROB_RUN_TOKENS_DIR, PROB_RUN_WORDS_DIR, all_60), kinds_of(all_60), C=0.01)
is_creative = np.array(kinds_of(all_60)) == "creative"
right_of_60 = [new_on_60["right"].sum()] + [((old_references[old] >= 50) == is_creative).sum() for old in OLD]
print("60 reference texts of the last meeting, right:", dict(zip(["new"] + OLD, right_of_60)), "| new wrong:",
      list(new_on_60.loc[~new_on_60["right"], "text"]))
fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), sharey=True)
panels = [(right_of_60, 60, "60 reference texts (as last week)"),
          (list(summary["new texts right"]), summary["new texts of"].iloc[0], "56 new texts, unseen by both")]
for ax, (counts, total, label) in zip(axes, panels):
    for position, right in enumerate(counts):
        ax.barh(position, right, height=0.6, color="#2a78d6" if position == 0 else "#b5b5b0")
        ax.text(right + 0.7, position, f"{right}/{total}", va="center")
    ax.set_title(label, loc="left")
    ax.set_xlim(0, total * 1.15)
    ax.set_xticks([])
    ax.spines[["top", "right", "bottom"]].set_visible(False)
axes[0].set_yticks(range(4), ["new: vectors", "old: top 1", "old: top 2", "old: top 3"])
axes[0].invert_yaxis()
fig.suptitle("Texts with the right label (factual or creative)", x=0.01, ha="left")
fig.tight_layout()
fig.savefig(FOLDER / "1_old_vs_new_right_labels.png", dpi=170)

# 2: every text's score, drawn like last week's score graphs (a row per kind). Left: last week's 60 reference texts
new_texts = texts[texts["group"] == "new texts"]
sums = log_odds(new_on_60["P(creative)"])
reference_scores = old_references.assign(new=score_100(sums, sums, flip=0), kind=kinds_of(all_60))
fig, axes = plt.subplots(4, 2, figsize=(12, 9), sharex=True, sharey=True)
for row, (score, title) in enumerate(zip(["new"] + OLD, ["NEW: vectors", "OLD: top 1", "OLD: top 2", "OLD: top 3"])):
    for ax, table, label in [(axes[row, 0], reference_scores, "60 reference texts (as last week)"),
                             (axes[row, 1], new_texts, f"{len(new_texts)} new texts")]:
        plot_human_scores(table.rename(columns={score: "score"})[["kind", "score"]], xlabel="", ax=ax)
        right = ((table[score] >= 50) == (table["kind"] == "creative")).sum()
        ax.set_title(f"{title}, {label}: {right}/{len(table)} right", fontsize=10.5)
axes[0, 0].set_xlim(-8, 120)
axes[0, 0].set_ylim(-0.45, 1.45)
for ax in axes[-1]:
    ax.set_xlabel("creativity score (50 = where the label flips)")
fig.tight_layout()
fig.savefig(FOLDER / "2_old_vs_new_every_text.png", dpi=170)

# 3: which part of the vector does the work
reference_names = list(every_text.loc[every_text["group"] == "references", "text"])     # trained on all 58, as the score
references = vectors_of(PROB_RUN_TOKENS_DIR, PROB_RUN_WORDS_DIR, reference_names)
new = vectors_of(PROB_RUN2_TOKENS_DIR, PROB_RUN2_WORDS_DIR, list(new_texts.index))
parts = {"all 211 numbers": list(references.columns), "198 common words only": STYLE_WORDS,
         "13 model numbers only": [c for c in references.columns if c not in STYLE_WORDS]}
rows = []
for part, columns in parts.items():
    model = train(references[columns], kinds_of(reference_names), C=0.01)
    right = (probability_creative(model, new[columns]) >= 0.5) == (new_texts["kind"] == "creative").to_numpy()
    own = leave_one_out(references[columns], kinds_of(reference_names), C=0.01).set_index("text")["right"]
    own = own[own.index.isin(texts.index)]
    rows.append({"the classifier sees": part, "references right": own.sum(), "references": len(own),
                 "new right": right.sum(), "new": len(right)})
leans = pd.DataFrame(rows).set_index("the classifier sees")
leans.to_csv(FOLDER / "tables" / "what_the_score_leans_on.csv")
print(leans.to_string())
fig, axes = plt.subplots(1, 2, figsize=(10, 2.7), sharey=True)
for ax, (right_column, label) in zip(axes, [("references right", "reference texts"), ("new right", "new texts")]):
    total = leans[right_column.split()[0]].iloc[0]
    ax.barh(range(3), leans[right_column], height=0.6, color="#2a78d6")
    for position, right in enumerate(leans[right_column]):
        ax.text(right + 0.7, position, f"{right}/{total}", va="center")
    ax.set_title(f"{total} {label}", loc="left")
    ax.set_xlim(0, total * 1.15)
    ax.set_xticks([])
    ax.spines[["top", "right", "bottom"]].set_visible(False)
axes[0].set_yticks(range(3), list(leans.index))
axes[0].invert_yaxis()
fig.suptitle("What the new score leans on: right labels with only part of the vector", x=0.01, ha="left")
fig.tight_layout()
fig.savefig(FOLDER / "3_what_the_new_score_leans_on.png", dpi=170)
