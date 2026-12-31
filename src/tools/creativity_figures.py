"""Figures of the creativity score on 0-100 (notebook 10, src.tools.creativity.score_100): 50 = as far from both
medoids, where the classifier's label flips; the human text farthest from 50 sits at 0 or 100."""
import matplotlib.pyplot as plt
import numpy as np

KIND_COLORS = {"factual": "#2a78d6", "creative": "#eb6834"}     # the same as the notebooks' other figures


def _score_axis(ax, xlabel):
    ax.set_xlim(-3, 103)
    ax.axvline(50, color="grey", linewidth=0.8, linestyle="--")
    ax.set_xlabel(xlabel)


def plot_human_scores(scores, xlabel="creativity score   (50 = where the classifier's label flips)", ax=None):
    """One dot per text (columns: kind, score), a row per kind. ax: a panel to draw on (e.g. one of several stacked
    panels); without it the figure gets its own panel."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 3.2))
    else:
        fig = ax.figure
    for row_number, kind_name in enumerate(["factual", "creative"]):
        values = scores[scores["kind"] == kind_name]["score"]
        jitter = np.random.default_rng(row_number).uniform(-0.15, 0.15, len(values))   # only to keep dots apart
        ax.scatter(values, row_number + jitter, color=KIND_COLORS[kind_name], s=28, alpha=0.8)
    ax.set_yticks([0, 1], ["factual texts", "creative texts"])
    _score_axis(ax, xlabel)
    ax.set_title("Creativity score of the human texts (one dot per text)")
    fig.tight_layout()
    return fig


def plot_human_ratios(ratios_by_classifier):
    """The raw ratio d_factual / (d_factual + d_creative), not stretched to 0-100: one panel per classifier
    ({title: table with columns kind, ratio}), one dot per text, a row per kind, all panels on the same x scale so
    their spreads can be compared. The dashed line at 0.5 is where the label flips."""
    fig, axes = plt.subplots(len(ratios_by_classifier), 1, figsize=(8, 2.2 * len(ratios_by_classifier) + 0.6),
                             sharex=True, squeeze=False)
    for ax, (title, table) in zip(axes[:, 0], ratios_by_classifier.items()):
        for row_number, kind_name in enumerate(["factual", "creative"]):
            values = table[table["kind"] == kind_name]["ratio"]
            jitter = np.random.default_rng(row_number).uniform(-0.15, 0.15, len(values))   # only to keep dots apart
            ax.scatter(values, row_number + jitter, color=KIND_COLORS[kind_name], s=28, alpha=0.8)
        ax.axvline(0.5, color="grey", linewidth=0.8, linestyle="--")
        ax.set_yticks([0, 1], ["factual texts", "creative texts"])
        ax.set_title(title, fontsize=10)
    axes[-1, 0].set_xlabel("ratio = d_factual / (d_factual + d_creative)   (0.5 = where the label flips)")
    fig.suptitle("Creativity ratio of the human texts, not stretched (one dot per text)", fontsize=11)
    fig.tight_layout()
    return fig


SET_TITLES = {"burst": "temperature bursts", "automatic": "automatic edits", "manual": "manual edits"}


def plot_hallucinated_scores(by_name, versions, kind_medians):
    """Where each original sits and where its hallucination moves it: one row per (original, hallucinated version,
    set), a dot at the original's score and an arrow to the version's score, with the change in points beside it.
    Grouped by set, creative texts first inside each set. Colour = the original's kind. For scale, dotted lines at the
    typical factual and the typical creative human text (kind_medians: {kind: median score}) and a dashed line at 50,
    where the label flips. A version whose label flips (its score crosses 50) says so in its name.
    by_name: scores indexed by text name (columns: kind, score on 0-100)."""
    set_order = []
    for _original, _edited, set_name in versions:
        if set_name not in set_order:
            set_order.append(set_name)

    rows = []                   # (y position, short name, change, kind), top to bottom
    headers = []                # (y position, set title)
    y = 0
    for set_name in set_order:
        headers.append((y, SET_TITLES.get(set_name, set_name)))
        y += 1
        for kind_name in ["creative", "factual"]:
            for original, edited, version_set in versions:
                if version_set != set_name or by_name.loc[original, "kind"] != kind_name:
                    continue
                before = by_name.loc[original, "score"]
                after = by_name.loc[edited, "score"]
                short_name = original.split("_", 1)[1]
                if (before <= 50) != (after <= 50):
                    short_name += " (label flips)"
                rows.append((y, short_name, before, after, kind_name))
                y += 1
        y += 0.6                # a little space before the next set

    fig, ax = plt.subplots(figsize=(8.5, 0.3 * y + 1.8))
    every_score = [r[2] for r in rows] + [r[3] for r in rows]
    low = min(every_score + [0]) - 6
    high = max(every_score + [100]) + 6
    for position, _name, before, after, kind_name in rows:
        color = KIND_COLORS[kind_name]
        ax.scatter([before], [position], s=30, color=color, zorder=3)
        points = round(after - before)
        if points == 0:                     # under a point: no arrow, its head would be bigger than the move
            ax.text(before + 1.5, position, "0", fontsize=8, va="center", ha="left")
            continue
        ax.annotate("", xy=(after, position), xytext=(before, position),
                    arrowprops={"arrowstyle": "-|>,head_length=0.5,head_width=0.25", "mutation_scale": 14,
                                "color": color, "linewidth": 1.4, "joinstyle": "miter", "capstyle": "butt",
                                "shrinkA": 0, "shrinkB": 0})
        label = f"{points:+d}"
        if after >= before:
            ax.text(after + 1.5, position, label, fontsize=8, va="center", ha="left")
        else:
            ax.text(after - 1.5, position, label, fontsize=8, va="center", ha="right")
    for position, title in headers:
        ax.text(low + 1, position, title, fontsize=9, fontweight="bold", va="center", ha="left")

    ax.axvline(50, color="black", linestyle="--", linewidth=0.8)
    ax.text(50, y - 0.2, "label\nflips", fontsize=8, color="black", ha="center", va="bottom")
    for kind_name in ["factual", "creative"]:
        ax.axvline(kind_medians[kind_name], color=KIND_COLORS[kind_name], linestyle=":", linewidth=1.2)
        ax.text(kind_medians[kind_name], y - 0.2, f"typical\n{kind_name} text", fontsize=8,
                color=KIND_COLORS[kind_name], ha="center", va="bottom")

    ax.set_xlim(low, high)
    ax.set_ylim(y, -1)                          # first set at the top
    ax.set_yticks([r[0] for r in rows], [r[1] for r in rows], fontsize=8)
    ax.set_xlabel("creativity score: dot = original, arrow = where the hallucination moves it")
    kind_gap = kind_medians["creative"] - kind_medians["factual"]
    inside = sum(1 for r in rows if abs(r[3] - r[2]) < kind_gap)
    ax.set_title(f"{inside} of {len(rows)} hallucinated texts move less than the gap between a typical factual and "
                 f"a typical creative text ({kind_gap:.0f} points)\n(colour = the original's kind)", fontsize=10)
    fig.tight_layout()
    return fig
