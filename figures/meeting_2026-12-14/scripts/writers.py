"""Graphs 5-7: our scores against the professional writers (the dataset of "Death of the Novel(ty)", 110 stories).
Run from the repo root: python figures/meeting_2026-12-14/scripts/writers.py"""
import sys
from pathlib import Path

sys.path.insert(0, ".")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config.paths import SCORE_TABLES_DIR, WITH_EXPRS_DIR

FOLDER = Path(__file__).parents[1]
ORANGE, GREY = "#eb6834", "#b5b5b0"
GROUP_NAMES = ["lowest\nquarter", "second", "third", "highest\nquarter"]

ratings = pd.read_csv(WITH_EXPRS_DIR / "prehlt_and_hlt_w_exprs.csv")
ratings["creative"] = (ratings["novel"] == 1) & (ratings["meaningful"] != 0) & (ratings["pragmatic"] != 0)
scores = pd.read_csv(SCORE_TABLES_DIR / "vector_scores.csv").query("group == 'dataset'").set_index("text")
scores["writers"] = 100 * ratings.groupby("gen_passage_id")["creative"].mean()

# 5: what the writers did, on three expressions from one AI story
STORY = "17338_olmo1"
EXAMPLES = ["a call against the conventions of verticality", "a whisper against the very nature of order",
            "and his work became the talk of the town"]
story = ratings[ratings["gen_passage_id"] == STORY]
columns = ["new", "makes sense", "fits the story", "creative\n(all three)"]
fig, ax = plt.subplots(figsize=(10, 3))
ax.axis("off")
ax.set_xlim(0, 10)
ax.set_ylim(-0.1, 3.9)
for position, column in enumerate(columns):
    ax.text(5.4 + 1.3 * position, 3.35, column, ha="center", va="center", fontsize=11, fontweight="bold")
for row, expression in enumerate(EXAMPLES):
    rated = story[story["expression"] == expression]
    assert rated[["novel", "meaningful", "pragmatic"]].notna().all().all()      # every question was really asked
    y = 2.4 - row
    ax.axhline(y + 0.5, color="#dddddd", linewidth=0.8)
    ax.text(0, y, f"“{expression}”", va="center", fontsize=11)
    counts = [(rated["novel"] == 1).sum(), (rated["meaningful"] == 1).sum(), (rated["pragmatic"] == 1).sum(), rated["creative"].sum()]
    print(expression, counts, len(rated))
    for position, count in enumerate(counts):
        last = position == 3
        ax.text(5.4 + 1.3 * position, y, f"{count} of {len(rated)}", ha="center", va="center", fontsize=11,
                color=ORANGE if last and count else "black", fontweight="bold" if last else "normal")
ax.set_title("What the writers did: three lines from one AI story, each judged by three writers", loc="left", fontsize=12)
fig.tight_layout()
fig.savefig(FOLDER / "5_what_the_writers_did.png", dpi=170)

# 6: the stories in four equal groups by each of our scores: how much did the writers mark as creative?
rng = np.random.default_rng(0)
rows = []
fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
for ax, (column, title) in zip(axes, [("surprisal score", "Stories sorted by SURPRISAL"), ("score", "Stories sorted by CREATIVITY SCORE")]):
    group = pd.qcut(scores[column], 4, labels=False)
    for number in range(4):
        values = scores.loc[group == number, "writers"].to_numpy()
        low, high = np.percentile(rng.choice(values, (5000, len(values))).mean(axis=1), [2.5, 97.5])
        mean = values.mean()
        rows.append({"sorted by": column, "group": number + 1, "stories": len(values), "writers: creative %": mean, "low (95%)": low, "high (95%)": high})
        ax.bar(number, mean, width=0.65, color=ORANGE if column == "surprisal score" else GREY)
        ax.plot([number, number], [low, high], color="black", linewidth=1)
        ax.text(number + 0.07, mean + 0.12, f"{mean:.1f}%", ha="left", fontsize=11, fontweight="bold")
    ax.set_title(title, loc="left", fontsize=11.5)
    ax.set_xticks(range(4), GROUP_NAMES)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("marked creative by the writers")
axes[0].set_yticks([0, 2, 4, 6, 8, 10], ["0%", "2%", "4%", "6%", "8%", "10%"])
fig.text(0.01, 0.01, "110 stories in four equal groups. Black line = 95% range of the average.", fontsize=9, color="#555555")
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig(FOLDER / "6_more_unusual_more_creative.png", dpi=170)
human = scores[scores["source"] == "human"]
group = pd.qcut(human["surprisal score"], 4, labels=False)
for number in range(4):
    rows.append({"sorted by": "surprisal score, 50 human stories only", "group": number + 1, "stories": int((group == number).sum()),
                 "writers: creative %": human.loc[group == number, "writers"].mean()})
pd.DataFrame(rows).round(2).to_csv(FOLDER / "tables" / "writers_by_score_group.csv", index=False)
print(pd.DataFrame(rows).round(1).to_string())

# 7: the average of each author: where surprisal goes wrong
AUTHORS = {"human": "New Yorker (50)", "olmo": "OLMo (50)", "claude": "Claude (5)", "gpt5": "GPT-5 (5)"}
averages = pd.DataFrame({label: scores.loc[scores["source"].str.startswith(key), ["writers", "surprisal score"]].mean()
                         for key, label in AUTHORS.items()}).T
averages.round(2).to_csv(FOLDER / "tables" / "writers_by_author.csv", index_label="author (stories)")
fig, axes = plt.subplots(1, 2, figsize=(10, 3), sharey=True)
for ax, column, title, form in [(axes[0], "writers", "WRITERS: marked creative", "{:.1f}%"), (axes[1], "surprisal score", "OUR SURPRISAL SCORE", "{:.0f}")]:
    ax.barh(range(4), averages[column], height=0.6, color=[ORANGE if "GPT" in name else GREY for name in averages.index])
    for position, value in enumerate(averages[column]):
        ax.text(value + averages[column].max() * 0.015, position, form.format(value), va="center", fontsize=11, fontweight="bold")
    ax.set_title(title, loc="left", fontsize=11.5)
    ax.set_xlim(0, averages[column].max() * 1.12)
    ax.set_xticks([])
    ax.spines[["top", "right", "bottom"]].set_visible(False)
axes[0].set_yticks(range(4), averages.index)
axes[0].invert_yaxis()
fig.tight_layout()
fig.savefig(FOLDER / "7_where_it_fails_gpt5.png", dpi=170)
