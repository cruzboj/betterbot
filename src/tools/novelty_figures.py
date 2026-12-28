"""Figures for the writers' novelty votes: AUC comparisons, how AUC is counted, and a setting sweep."""
import textwrap

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

ACCENT, SECOND, MUTED, INK, INK_2 = "#257de0", "#f47230", "#c4c4c4", "#191919", "#666666"
AUC_EXPLAINED = ("What AUC is: take every pair of one novel and one ordinary expression and ask which one the method scored higher. "
                 "AUC is the share of pairs where the novel one won (a tie counts half). 0.5 = a coin flip, 1 = the novel one always wins. "
                 "It needs no cut-off and is not fooled by how rare novel expressions are.")


def plot_auc_bars(labels, aucs, title, note="", highlight=None, reference=None, ax=None):
    """One bar per method, drawn from chance (AUC 0.5) to its AUC, best on top. highlight: the label drawn in the accent
    colour (the rest grey). reference: (label, auc) drawn as a dashed line, e.g. how well the writers agree."""
    order = np.argsort(aucs)
    labels, aucs = [labels[i] for i in order], [aucs[i] for i in order]
    if ax is None:
        _, ax = plt.subplots(figsize=(11, 0.6 * len(labels) + 2.4))
    y = np.arange(len(labels))
    ax.barh(y, [a - 0.5 for a in aucs], left=0.5, height=0.6,
            color=[ACCENT if label == highlight else MUTED for label in labels])
    for yi, a in zip(y, aucs):
        ax.text(a + 0.004, yi, f"{a:.2f}", va="center", fontsize=10, color=INK)
    ax.set_yticks(y, labels, fontsize=10, color=INK)
    ax.axvline(0.5, color=INK_2, lw=1)
    ax.text(0.5, len(labels) - 0.35, " chance", fontsize=9, color=INK_2, va="bottom")
    if reference:
        ax.axvline(reference[1], color=INK_2, lw=1, ls="--")
        ax.text(reference[1], len(labels) - 0.35, f" {reference[0]} {reference[1]:.2f}", fontsize=9, color=INK_2, va="bottom")
    ax.set_xlim(0.45, max(aucs) + 0.06); ax.set_ylim(-0.6, len(labels) - 0.1)
    ax.set_xlabel("AUC   (0.5 = coin flip, 1 = every novel expression ranked above every ordinary one)", fontsize=9, color=INK_2, loc="left")
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.figure.suptitle(textwrap.fill(title, 90), x=0.01, ha="left", fontsize=12, color=INK)
    note = (note + "\n" if note else "") + AUC_EXPLAINED
    ax.figure.text(0.01, 0.01, "\n".join(textwrap.fill(part, 150) for part in note.split("\n")), fontsize=8, color=INK_2, va="bottom")
    ax.figure.tight_layout(rect=(0, 0.2, 1, 1))
    return ax


def plot_auc_explained(score, novel, expressions, title, votes=None, novel_pool=None, pool_label="", per_group=5):
    """How AUC is counted, on a small real example: `per_group` novel and ordinary expressions taken at evenly spread
    points of each group's scores (so the example looks like the whole set). Left: their scores. Right: every novel x
    ordinary pair, ticked when the novel one scored higher. votes: the model's final 0-3 per expression, shown as
    "votes (score)". novel_pool: True for the novel expressions the examples may come from (e.g. all writers agreed),
    named by pool_label; the count in step 3 always uses every expression. Returns (fig, AUC of the whole set)."""
    score, novel, expressions = np.asarray(score, dtype=float), np.asarray(novel, dtype=bool), np.asarray(expressions, dtype=object)
    a, b = score[novel], score[~novel]
    shown = [f"{score[i]:.2f}" if votes is None else f"{int(votes[i])} ({score[i]:.2f})" for i in range(len(score))]
    auc = ((a[:, None] > b[None, :]).sum() + (a[:, None] == b[None, :]).sum() / 2) / (len(a) * len(b))
    spots = (np.arange(per_group) + 0.5) / per_group
    pools = {True: novel if novel_pool is None else novel & np.asarray(novel_pool, dtype=bool), False: ~novel}
    pick = {group: np.flatnonzero(pool)[np.argsort(score[pool])][(spots * pool.sum()).astype(int)] for group, pool in pools.items()}
    rank = (-score).argsort().argsort() + 1
    rows = sorted(np.r_[pick[True], pick[False]], key=lambda i: score[i])
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1.6, 1]})
    for y, i in enumerate(rows):
        colour = ACCENT if novel[i] else MUTED
        left.plot([0, score[i]], [y, y], color=colour, lw=2)
        left.plot(score[i], y, "o", ms=9, color=colour)
        left.text(score[i] + 0.03 * score.max(), y, f"{shown[i]}   rank {rank[i]:,} of {len(score):,}", va="center", fontsize=9, color=INK)
    short = [x if len(x) <= 42 else x[:40] + "..." for x in expressions[rows]]
    left.set_yticks(range(len(rows)), short, fontsize=9)
    for tick, i in zip(left.get_yticklabels(), rows):
        tick.set_color(ACCENT if novel[i] else INK_2)
    left.set_xlabel("internal score (3 x the chance one writer says novel)", color=INK_2); left.set_xlim(0, score[rows].max() * 1.55)
    left.set_title("1. The model scores each expression: " + ("final 0-3 (internal score)" if votes is not None else "internal score")
                   + f"\n(blue = {pool_label or 'a writer said novel'}, grey = no writer did)", loc="left", fontsize=10, color=INK)
    na, nb_ = pick[True][np.argsort(score[pick[True]])], pick[False][np.argsort(score[pick[False]])]
    won = score[na][:, None] > score[nb_][None, :]
    right.imshow(won, cmap=matplotlib.colors.ListedColormap(["#eeeeee", "#cfe3fa"]), vmin=0, vmax=1)
    for r in range(per_group):
        for c in range(per_group):
            right.text(c, r, "\u2713" if won[r, c] else "\u2717", ha="center", va="center", fontsize=14,
                       color=ACCENT if won[r, c] else INK_2)
    right.set_xticks(range(per_group), [shown[i] for i in nb_], fontsize=9, color=INK_2)
    right.set_yticks(range(per_group), [shown[i] for i in na], fontsize=9, color=ACCENT)
    right.set_xlabel("grey (ordinary) expressions' scores", color=INK_2); right.set_ylabel("blue (novel) expressions' scores", color=ACCENT)
    right.set_title(f"2. Every blue with every grey:\nis blue's internal score higher?\n{won.sum()} of {won.size} pairs \u2713 = {won.mean():.2f}",
                    loc="left", fontsize=10, color=INK)
    for ax in (left, right):
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, color=INK)
    fig.text(0.01, 0.01, f"Examples: {per_group} of each kind at evenly spread scores.\n3. Doing the same for all {len(a):,} novel x {len(b):,} ordinary expressions ({len(a) * len(b):,} pairs): "
             f"the novel one is higher in {auc:.1%} of them. That share is the AUC = {auc:.2f}.", fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    return fig, auc


def plot_setting_sweep(labels, cv_auc, title, xlabel, series=None):
    """CV AUC per setting (e.g. how many PCA directions the vector keeps), one line per series.
    cv_auc: {series name: [auc per label]}."""
    fig, ax = plt.subplots(figsize=(9, 4.2))
    colours = [ACCENT, SECOND]
    for k, ((name, values), colour) in enumerate(zip(cv_auc.items(), colours)):
        ax.plot(range(len(labels)), values, marker="o", ms=8, lw=2, color=colour, label=name)
        best = int(np.nanargmax(values))
        ax.annotate(f"best {values[best]:.3f}", (best, values[best]), textcoords="offset points", xytext=(0, 10 if k else -18),
                    ha="center", fontsize=9, color=INK)
    ax.set_xticks(range(len(labels)), labels)
    ax.set_xlabel(xlabel, color=INK_2); ax.set_ylabel("AUC, 5-fold CV on the 70 training stories", color=INK_2)
    if len(cv_auc) > 1:
        ax.legend(frameon=False, fontsize=9)
    ax.grid(axis="y", color="#e6e6e6"); ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_title(title, loc="left", fontsize=12, color=INK)
    fig.tight_layout()
    return fig



SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")


def plot_scores_through_story(panels, votes, expressions, title, top=4, numbers=None, spread=0):
    """The expressions' scores in story order, one coloured line per signal, the annotators' votes in black.
    panels: {panel title: table, one row per expression and one column per signal (at most 8), same columns in each}.
    A line runs straight over an expression with no score. votes: one per expression, NaN = never rated (no black mark);
    expressions with a vote get a grey band. top: the highest possible score.
    numbers: each expression's number in the story, when only some of them are drawn (default 1, 2, 3...).
    spread: for whole-number scores, the height over which the signals are shifted apart so equal ones don't hide each other."""
    columns = list(next(iter(panels.values())).columns)
    assert len(columns) <= len(SERIES), "too many signals for one figure"
    x, votes = np.arange(1, len(expressions) + 1), np.asarray(votes, dtype=float)
    fig, axes = plt.subplots(len(panels), 1, figsize=(17, 3.9 * len(panels) + 2.4), sharex=True, squeeze=False, layout="constrained")
    for ax, (name, table) in zip(axes[:, 0], panels.items()):
        for spot in x[votes > 0]:
            ax.axvspan(spot - 0.5, spot + 0.5, color="#e7e7e7", lw=0)
        for color, column, shift in zip(SERIES, columns, np.linspace(spread / 2, -spread / 2, len(columns))):
            scored = table[column].notna().to_numpy()
            ax.plot(x[scored], table[column].to_numpy(dtype=float)[scored] + shift, color=color, lw=1.8, label=column)
        ax.vlines(x, 0, votes, color=INK, lw=2.5, zorder=4)
        ax.plot(x, votes, ls="none", marker="D", ms=6, color=INK, mec="white", mew=0.8, zorder=5, clip_on=False,
                label="annotators' votes")
        ax.set_ylim(-0.1 - spread / 2, top + 0.1 + spread / 2); ax.set_yticks(range(top + 1)); ax.set_xlim(0.3, len(x) + 0.7)
        ax.grid(axis="y", color="#e7e7e7", lw=0.7); ax.set_axisbelow(True)
        ax.set_title(name, loc="left", fontsize=10, color=INK_2)
        ax.set_ylabel(f"score (0-{top})", fontsize=9, color=INK_2)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[-1, 0].set_xticks(x, [f"{textwrap.shorten(e, 32, placeholder='...')}  {i}" for i, e in zip(x if numbers is None else numbers, expressions)], rotation=90, fontsize=7.5)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper left", ncols=len(labels), fontsize=9, frameon=False,
               title=title, title_fontsize=13, alignment="left")
    return fig
