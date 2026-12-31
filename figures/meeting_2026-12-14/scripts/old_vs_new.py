"""How many labels are right, the new score against the three old ones -> tables/old_vs_new_summary.csv
Run from the repo root, after notebooks/exploration/07_creativity_score.ipynb: python figures/meeting_2026-12-14/scripts/old_vs_new.py"""
from pathlib import Path

import pandas as pd

TABLES = Path(__file__).parents[1] / "tables"
texts = pd.read_csv(TABLES / "old_vs_new_per_text.csv")
rows = []
for score in ["new", "old top 1", "old top 2", "old top 3"]:
    right = (texts[score] >= 50) == (texts["kind"] == "creative")
    row = {"score": score}
    for group, of_group in texts.groupby("group", sort=False):
        row[f"{group} right"], row[f"{group} of"] = right[of_group.index].sum(), len(of_group)
        for kind, of_kind in of_group.groupby("kind", sort=False):
            row[f"{group}, {kind} right"] = f"{right[of_kind.index].sum()}/{len(of_kind)}"
    rows.append(row)
summary = pd.DataFrame(rows).set_index("score")
summary.to_csv(TABLES / "old_vs_new_summary.csv")
print(summary.T.to_string())
