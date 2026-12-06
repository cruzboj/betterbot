"""Figures of the creativity score (notebook 10). The score (ratio) runs from 0 (the factual medoid) to 1 (the
creative one); 0.5 = as far from both, where the classifier's label flips."""
import matplotlib.pyplot as plt
import numpy as np

KIND_COLORS = {"factual": "#2a78d6", "creative": "#eb6834"}     # the same as the notebooks' other figures


def _score_axis(ax, xlabel):
    ax.set_xlim(-0.03, 1.03)
    ax.axvline(0.5, color="grey", linewidth=0.8, linestyle="--")
    ax.set_xlabel(xlabel)


def plot_human_scores(scores, xlabel="0 = factual medoid, 1 = creative medoid"):
    """One dot per text (columns: kind, ratio), a row per kind."""
    fig, ax = plt.subplots(figsize=(8, 3.2))
    for row_number, kind_name in enumerate(["factual", "creative"]):
        values = scores[scores["kind"] == kind_name]["ratio"]
        jitter = np.random.default_rng(row_number).uniform(-0.15, 0.15, len(values))   # only to keep dots apart
        ax.scatter(values, row_number + jitter, color=KIND_COLORS[kind_name], s=28, alpha=0.8)
    ax.set_yticks([0, 1], ["factual texts", "creative texts"])
    _score_axis(ax, xlabel)
    ax.set_title("Creativity score of the human texts (one dot per text)")
    fig.tight_layout()
    return fig


def plot_hallucinated_scores(by_name, versions):
    """An arrow per (original, hallucinated version, set): from the original's score to the version's.
    by_name: scores indexed by text name (columns: kind, ratio). Colour = the original's kind."""
    fig, ax = plt.subplots(figsize=(8, 0.32 * len(versions) + 1.5))
    for row_number, (original, edited, _set) in enumerate(versions):
        start, end = by_name.loc[original, "ratio"], by_name.loc[edited, "ratio"]
        color = KIND_COLORS[by_name.loc[original, "kind"]]
        ax.annotate("", xy=(end, row_number), xytext=(start, row_number),
                    arrowprops={"arrowstyle": "->", "color": color, "lw": 1.5})
        ax.scatter([start], [row_number], color=color, s=22, zorder=3)
    ax.set_yticks(range(len(versions)), [f"{s}: {o.split('_', 1)[1]}" for o, _e, s in versions], fontsize=8)
    _score_axis(ax, "dot = original, arrow head = with the hallucination")
    ax.set_title("Does a hallucination change how creative a text scores? (colour = the original's kind)")
    fig.tight_layout()
    return fig
