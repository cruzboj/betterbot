"""The result figures: one message each, shared colours (palette checked for colour-blind safety)."""
import matplotlib.pyplot as plt
import numpy as np

from src.tools.cluster import in_right_cluster
from config.paths import SIGNALS_FIGURES_DIR as FIGURES_DIR
from config.qwen_config import EVOLVING_WINDOW

KIND_COLORS = {"factual": "#2a78d6", "creative": "#eb6834"}
FAMILY_COLORS = {"guess meaning": "#6250d6", "model confidence": "#1baf7a", "mixed": "#c98a1b",
                 "two signals": "#eb6834"}
INK = "#0b0b0b"
INK_SOFT = "#52514e"
GRID = "#e4e3df"


def clean_axes(ax, grid_axis="x"):
    """Light grid on one axis, no top/right frame, soft tick labels."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_SOFT, labelsize=9)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def save(fig, file_name, tries=3):
    """Save to results/figures. OneDrive sometimes refuses to overwrite a synced file (OSError 22);
    then the old file is removed and the save retried."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / file_name
    for attempt in range(tries):
        try:
            fig.savefig(path, dpi=220, bbox_inches="tight")     # sharp enough for full-slide use
            return path
        except OSError:
            if attempt == tries - 1:
                raise
            path.unlink(missing_ok=True)


def short_name(text_name):
    """'factual_wiki_volcano' -> 'wiki volcano'."""
    for prefix in ("factual_", "creative_"):
        if text_name.startswith(prefix):
            return text_name[len(prefix):].replace("_", " ")
    return text_name


# ------------------------------------------------------------------------------------------
# figure 1: what a curve is
# ------------------------------------------------------------------------------------------
def plot_example_curves(signal_name, examples):
    """examples: [(text name, kind, curve), ...]. Each curve drawn as it is, one panel per text,
    same y-axis, so the two kinds can be compared by eye."""
    fig, axes = plt.subplots(len(examples), 1, figsize=(12, 2.2 * len(examples)), sharey=True)
    for ax, (name, text_kind, values) in zip(axes, examples):
        positions = np.arange(1, len(values) + 1)
        ax.plot(positions, values, color=KIND_COLORS[text_kind], lw=1.2)
        ax.set_title(f"{text_kind.upper()}: {short_name(name)}  ({len(values)} measured words)", loc="left",
                     fontsize=10, color=INK)
        ax.set_xlim(1, len(values))
        clean_axes(ax, grid_axis="y")
    axes[-1].set_xlabel("measured word (noun/verb) in reading order", color=INK_SOFT)
    fig.supylabel(signal_name, color=INK_SOFT, fontsize=10)
    fig.suptitle("A curve = one value per word, in reading order. Each text is one curve.", x=0.01, ha="left",
                 fontsize=12, color=INK)
    fig.tight_layout()
    return fig


def plot_lca_curve(heights, title="LCA height"):
    """One text's LCA heights, one value per measured word, drawn as they are. A word WordNet doesn't know
    (None / NaN) leaves a gap instead of a fake 0."""
    values = []
    for height in heights:
        if height is None:
            values.append(np.nan)
        else:
            values.append(float(height))
    positions = np.arange(1, len(values) + 1)
    fig, ax = plt.subplots(figsize=(12, 2.6))
    ax.plot(positions, values, color=FAMILY_COLORS["guess meaning"], lw=1.2)
    ax.set_title(title, loc="left", fontsize=10, color=INK)
    ax.set_xlim(1, max(len(values), 2))
    ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True))          # heights are whole WordNet levels
    ax.set_xlabel("measured word (noun/verb) in reading order", color=INK_SOFT)
    ax.set_ylabel("LCA height", color=INK_SOFT)
    clean_axes(ax, grid_axis="y")
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------------------------------
# figure 2: every signal in one chart
# ------------------------------------------------------------------------------------------
def plot_summary(results, title=None, xlabel=None, by_family=True, half_line=True):
    """One bar per signal: texts in their own kind's cluster (of 25), or any other count of texts got right
    (`title` and `xlabel` then say what was counted). Colour = signal family (one colour if not `by_family`);
    a dashed line at half the texts (coin flip) if `half_line`."""
    ordered = results.sort_values("correct")
    fig, ax = plt.subplots(figsize=(14, 0.3 * len(ordered) + 1.6))
    for row, (_index, result) in enumerate(ordered.iterrows()):
        ax.barh(row, result["correct"], height=0.65,
                color=FAMILY_COLORS[result["family"]] if by_family else FAMILY_COLORS["guess meaning"])
        ax.text(result["correct"] + 0.2, row, f"{result['correct']}/{result['texts']}", va="center", fontsize=8.5,
                color=INK)
    texts = int(ordered["texts"].iloc[0])
    handles = []
    if half_line:
        handles.append(ax.axvline(texts / 2, color=INK_SOFT, lw=1, ls="--", label="half (coin flip)"))
    ax.set_yticks(range(len(ordered)), ordered["name"], fontsize=9)
    ax.set_xlim(0, texts + 2)
    ax.set_xlabel(xlabel or f"texts in the cluster of their own kind (out of {texts})", color=INK_SOFT)
    for family, color in FAMILY_COLORS.items():
        if not by_family or family not in set(ordered["family"]):
            continue
        handles.append(plt.Rectangle((0, 0), 1, 1, color=color, label=family))
    if handles:
        ax.legend(handles=handles, frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=9)
    best = ordered.iloc[-1]
    if title is None:
        title = (f"How well each signal groups the texts by kind. Best: {best['name']} "
                 f"({best['correct']}/{best['texts']})")
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    clean_axes(ax)
    fig.tight_layout()
    return fig


def plot_mislabelled(counts, out_of, title=None):
    """One bar per text: how many of `out_of` classifiers (e.g. signal pairs) gave it the wrong kind; the most
    missed on top. Colour = the text's real kind (from its name)."""
    ordered = sorted(counts.items(), key=lambda item: item[1])
    fig, ax = plt.subplots(figsize=(9, 0.3 * len(ordered) + 1.6))
    for row, (name, count) in enumerate(ordered):
        ax.barh(row, count, height=0.65, color=KIND_COLORS[name.split("_")[0]])
        ax.text(count + 0.4, row, str(count), va="center", fontsize=8.5, color=INK)
    ax.set_yticks(range(len(ordered)), [short_name(name) for name, _count in ordered], fontsize=9)
    ax.set_xlim(0, out_of + 3)
    ax.set_xlabel(f"classifiers that gave the text the wrong kind (out of {out_of})", color=INK_SOFT)
    handles = [plt.Rectangle((0, 0), 1, 1, color=color, label=kind) for kind, color in KIND_COLORS.items()]
    ax.legend(handles=handles, title="real kind", frameon=False, loc="lower right", fontsize=9)
    ax.set_title(title or "Which texts get the wrong kind", loc="left", fontsize=11, color=INK)
    clean_axes(ax)
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------------------------------
# figure 3: the text map of one signal
# ------------------------------------------------------------------------------------------
def plot_text_map(signal_name, coordinates, names, kinds, labels, centres):
    """Each text is a dot with its name; close dots = similar curves (DTW). Colour = real kind. Filled / hollow =
    the two clusters k-medoids found; a black ring marks each cluster's centre text. Texts in the other kind's
    cluster have their name in bold."""
    kinds = np.asarray(kinds)
    correct = in_right_cluster(kinds, labels)
    fig, ax = plt.subplots(figsize=(8, 6.5))
    for index in range(len(names)):
        color = KIND_COLORS[kinds[index]]
        x, y = coordinates[index]
        if labels[index] == 0:
            ax.scatter(x, y, s=110, color=color, edgecolor=INK, linewidth=0.6, zorder=3)
        else:
            ax.scatter(x, y, s=110, facecolor="white", edgecolor=color, linewidth=2.2, zorder=3)
        if correct[index]:
            weight = "normal"
        else:
            weight = "bold"
        label = short_name(names[index])
        if index in centres:
            ax.scatter(x, y, s=420, facecolor="none", edgecolor=INK, linewidth=1.6, zorder=2)
            label += " (centre)"
        ax.annotate(label, (x, y), xytext=(8, 6), textcoords="offset points", fontsize=8,
                    color=INK, fontweight=weight)
    legend_items = [
        plt.scatter([], [], s=90, color=KIND_COLORS["factual"], label="factual text"),
        plt.scatter([], [], s=90, color=KIND_COLORS["creative"], label="creative text"),
        plt.scatter([], [], s=90, color="#999999", edgecolor=INK, label="cluster A (filled)"),
        plt.scatter([], [], s=90, facecolor="white", edgecolor="#999999", linewidth=2, label="cluster B (hollow)"),
        plt.scatter([], [], s=200, facecolor="none", edgecolor=INK, linewidth=1.6, label="cluster centre"),
    ]
    ax.legend(handles=legend_items, frameon=False, fontsize=9, loc="best")
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.set_title(f"{signal_name}: {int(correct.sum())} of {len(names)} texts sit with their own kind\n"
                 "close dots = similar curves (bold: texts in the other kind's cluster)", loc="left", fontsize=11,
                 color=INK)
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------------------------------
# figure 5: dendrogram (hierarchical clustering, complete linkage)
# ------------------------------------------------------------------------------------------
def plot_dendrogram(signal_name, joins, names, kinds, correct_when_cut):
    """The tree of joins: texts on the left (name coloured by real kind), joined further right the less
    similar they are. The two branches left before the last join are drawn black and grey."""
    from scipy.cluster.hierarchy import dendrogram, set_link_color_palette

    set_link_color_palette([INK, "#8a8880"])     # the two branches: neutral, so only the names carry kind colours
    kinds = np.asarray(kinds)
    labels = []
    for index in range(len(names)):
        labels.append(short_name(names[index]))
    last_join_height = joins[-1, 2]
    fig, ax = plt.subplots(figsize=(9, 0.32 * len(names) + 1.6))
    result = dendrogram(joins, labels=labels, orientation="left", ax=ax, color_threshold=last_join_height * 0.999,
                        above_threshold_color="#cfcdc6")
    for tick, leaf in zip(ax.get_yticklabels(), result["leaves"]):
        tick.set_color(KIND_COLORS[kinds[leaf]])
        tick.set_fontsize(9)
    ax.set_xlabel("DTW distance between the farthest texts of the two joined clusters", color=INK_SOFT)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(axis="x", colors=INK_SOFT, labelsize=8)
    ax.set_title(f"{signal_name}: tree of the most similar texts (complete linkage)\n"
                 f"names: blue = factual, orange = creative.  Cut into 2 branches: {correct_when_cut} of {len(names)} "
                 f"texts sit with their own kind", loc="left", fontsize=10, color=INK)
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------------------------------
# figure 4: the same map in 3D, interactive (rotate / zoom in a browser)
# ------------------------------------------------------------------------------------------
def plot_text_map_3d(signal_name, coordinates, names, kinds, labels, centres, fit):
    """Interactive 3D text map (plotly). Colour = real kind; filled / open circle = the two clusters; a black
    diamond marks each cluster's centre text; names of texts in the other kind's cluster are marked with *."""
    import plotly.graph_objects as go

    kinds = np.asarray(kinds)
    correct = in_right_cluster(kinds, labels)
    fig = go.Figure()
    for text_kind in ["factual", "creative"]:
        for cluster_label, cluster_name, symbol in [(0, "cluster A", "circle"), (1, "cluster B", "circle-open")]:
            members = []
            for index in range(len(names)):
                if kinds[index] == text_kind and labels[index] == cluster_label:
                    members.append(index)
            if not members:
                continue
            texts = []
            for index in members:
                name = short_name(names[index])
                if not correct[index]:
                    name = "*" + name
                texts.append(name)
            fig.add_trace(go.Scatter3d(
                x=coordinates[members, 0], y=coordinates[members, 1], z=coordinates[members, 2],
                mode="markers+text", text=texts, textposition="top center", textfont={"size": 10, "color": INK},
                marker={"size": 7, "color": KIND_COLORS[text_kind], "symbol": symbol,
                        "line": {"width": 2, "color": KIND_COLORS[text_kind]}},
                name=f"{text_kind}, {cluster_name}", hovertemplate="%{text}<extra></extra>"))
    centre_names = []
    for index in centres:
        centre_names.append(f"centre: {short_name(names[index])}")
    fig.add_trace(go.Scatter3d(
        x=coordinates[centres, 0], y=coordinates[centres, 1], z=coordinates[centres, 2], mode="markers",
        marker={"size": 16, "symbol": "diamond-open", "color": INK, "line": {"width": 2, "color": INK}},
        text=centre_names, name="cluster centre", hovertemplate="%{text}<extra></extra>"))
    axis = {"showticklabels": False, "title": "", "showbackground": False, "gridcolor": GRID}
    fig.update_layout(
        title=f"{signal_name}: {int(correct.sum())} of {len(names)} texts sit with their own kind<br>"
              f"<sup>close dots = similar curves; * = in the other kind's cluster; map fit {fit:.2f} "
              f"(1 = perfect). Drag to rotate.</sup>",
        scene={"xaxis": axis, "yaxis": axis, "zaxis": axis}, width=900, height=750,
        legend={"itemsizing": "constant"}, paper_bgcolor="white")
    return fig


def save_html(fig, file_name):
    """Save an interactive plotly figure to results/figures/3d (plotly is loaded from its CDN when opened)."""
    folder = FIGURES_DIR / "3d"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / file_name
    fig.write_html(path, include_plotlyjs="cdn")
    return path


# ------------------------------------------------------------------------------------------
# figure 6: one hot burst inside a clean text (notebook 03)
# ------------------------------------------------------------------------------------------
HALLUCINATION_COLOR = "#c0392b"


def save_to(fig, folder, file_name, tries=3):
    """Save a figure into another folder than results/figures (e.g. the burst results), with the same
    OneDrive retry as save()."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / file_name
    for attempt in range(tries):
        try:
            fig.savefig(path, dpi=220, bbox_inches="tight")
            return path
        except OSError:
            if attempt == tries - 1:
                raise
            path.unlink(missing_ok=True)


def plot_bursts_stacked(signal_name, texts):
    """One row per text: its raw curve (black) over its clean original's (grey; the same up to the burst), the hot
    burst shaded red, and a red dot on each word marked as a wrong fact. texts: [{"name", "values", "clean_values",
    "burst": (first, last) curve position or None, "marks": [(curve position, label), ...]}, ...]."""
    fig, axes = plt.subplots(len(texts), 1, figsize=(13, 1.9 * len(texts) + 0.9), squeeze=False)
    axes = axes[:, 0]
    for ax, text in zip(axes, texts):
        clean, values = np.asarray(text["clean_values"]), np.asarray(text["values"])
        ax.plot(np.arange(1, len(clean) + 1), clean, color="#c9c7c0", lw=0.9, label="clean original")
        ax.plot(np.arange(1, len(values) + 1), values, color=INK, lw=0.9, label="with a hot burst")
        if text["burst"] is not None:
            first, last = text["burst"]
            ax.axvspan(first + 0.5, last + 1.5, color=HALLUCINATION_COLOR, alpha=0.15, lw=0, label="hot burst")
        if text["marks"]:
            positions = [position for position, _label in text["marks"]]
            ax.scatter(np.asarray(positions) + 1, values[positions], s=28, color=HALLUCINATION_COLOR, zorder=5,
                       label="wrong fact")
            for number, (position, label) in enumerate(text["marks"]):
                ax.annotate(label, (position + 1, values[position]), xytext=(4, 4 + 10 * (number % 3)),
                            textcoords="offset points",
                            fontsize=7, color=HALLUCINATION_COLOR)
        ax.set_title(text["name"].replace("_", " "), loc="left", fontsize=9, color=INK_SOFT)
        clean_axes(ax, grid_axis="y")
    axes[0].legend(frameon=False, fontsize=8, loc="upper right", ncol=4, bbox_to_anchor=(1, 1.45))
    axes[-1].set_xlabel("measured word (noun/verb) in reading order", color=INK_SOFT)
    fig.suptitle(f"{signal_name}: the curve with a hot burst (red) over its clean original (grey)",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout()
    return fig


def plot_distance_stacked(signal_name, texts, ceiling):
    """One row per text, one line each: the burst text's distance to the nearest real writing at every word (each
    point covers the last EVOLVING_WINDOW words), the highest distance any real text reaches (dashed), and the burst
    zone shaded (the burst plus the words whose look-back still covers it).
    texts: [{"name", "distance": array per word, "burst": (first, last) curve position or None}, ...]."""
    fig, axes = plt.subplots(len(texts), 1, figsize=(13, 1.7 * len(texts) + 0.9), squeeze=False)
    axes = axes[:, 0]
    top = ceiling * 1.08
    for ax, text in zip(axes, texts):
        distance = np.asarray(text["distance"], dtype=float)
        ax.plot(np.arange(1, len(distance) + 1), distance, color=INK, lw=1.1, label="distance to real writing")
        ax.axhline(ceiling, color=INK_SOFT, lw=1.0, ls="--", label="highest any real text reaches")
        if text["burst"] is not None:
            first, last = text["burst"]
            zone_end = min(last + EVOLVING_WINDOW - 1, len(distance) - 1)
            ax.axvspan(first + 0.5, zone_end + 1.5, color=HALLUCINATION_COLOR, alpha=0.15, lw=0,
                       label=f"burst zone (burst + {EVOLVING_WINDOW - 1} words)")
        ax.set_ylim(0, top)
        ax.set_title(text["name"].replace("_", " "), loc="left", fontsize=9, color=INK_SOFT)
        clean_axes(ax, grid_axis="y")
    axes[0].legend(frameon=False, fontsize=8, loc="upper right", ncol=3, bbox_to_anchor=(1, 1.5))
    axes[-1].set_xlabel("measured word (noun/verb) in reading order", color=INK_SOFT)
    fig.suptitle(f"{signal_name}: how unlike real writing the last {EVOLVING_WINDOW} words are",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------------------------------
# notebook 04: which cluster the hot part of a burst text reads like
# ------------------------------------------------------------------------------------------
def plot_piece_shares(shares):
    """One panel per signal. For each window size: one dot per text for the hot part of its burst text (red) and
    for the same words of its clean original (grey); the height is the share of those words whose last `window`
    words are closer to the creative cluster than to the factual one."""
    signals = list(dict.fromkeys(shares["signal"]))
    fig, axes = plt.subplots(1, len(signals), figsize=(4.2 * len(signals), 3.8), sharey=True, squeeze=False)
    axes = axes[0]
    for ax, signal_name in zip(axes, signals):
        rows = shares[shares["signal"] == signal_name]
        windows = sorted(set(rows["window"]))
        positions = {window: index for index, window in enumerate(windows)}
        x = rows["window"].map(positions).to_numpy(dtype=float)
        ax.scatter(x - 0.12, rows["same words in clean original"], s=28, color="#a8a6a0",
                   label="same words, clean original", zorder=3)
        ax.scatter(x + 0.12, rows["hot part"], s=28, color=HALLUCINATION_COLOR, label="hot part of the burst text",
                   zorder=3)
        ax.axhline(0.5, color=INK_SOFT, lw=0.8, ls="--")
        ax.set_xticks(range(len(windows)), [str(window) for window in windows])
        ax.set_xlabel("window (words)", color=INK_SOFT)
        ax.set_ylim(-0.03, 1.03)
        ax.set_title(signal_name, loc="left", fontsize=10, color=INK)
        clean_axes(ax, grid_axis="y")
    axes[0].set_ylabel("share of words nearer the creative cluster", color=INK_SOFT)
    axes[-1].legend(frameon=False, fontsize=8.5, loc="lower right")
    fig.suptitle("Which kind of human writing the hot part reads like, at each window size", x=0.01, ha="left",
                 fontsize=12, color=INK)
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------------------------------
# notebook 05: curves as waves
# ------------------------------------------------------------------------------------------
def plot_curve_and_spectrum(signal_name, examples):
    """examples: [(label, curve, spectrum, colour), ...]. One row per example: its curve (left) and the size of each
    wave speed in it (right), same axes on every row."""
    fig, axes = plt.subplots(len(examples), 2, figsize=(12, 2.4 * len(examples)), sharey="col", squeeze=False,
                             gridspec_kw={"width_ratios": [1.6, 1]})
    for row, (label, curve, spectrum_values, color) in enumerate(examples):
        curve_ax, spectrum_ax = axes[row]
        curve_ax.plot(np.arange(1, len(curve) + 1), curve, color=color, lw=1.1)
        curve_ax.set_title(f"{label}: the curve", loc="left", fontsize=10, color=INK)
        spectrum_ax.plot(np.arange(1, len(spectrum_values) + 1), spectrum_values, color=color, lw=1.1)
        spectrum_ax.set_title(f"{label}: its spectrum", loc="left", fontsize=10, color=INK)
        clean_axes(curve_ax, grid_axis="y")
        clean_axes(spectrum_ax, grid_axis="y")
    axes[-1][0].set_xlabel("measured word in reading order", color=INK_SOFT)
    axes[-1][1].set_xlabel("waves over the whole (stretched) text: slow ← → fast", color=INK_SOFT)
    fig.suptitle(f"{signal_name}: a curve and how much of each wave speed it holds", x=0.01, ha="left",
                 fontsize=12, color=INK)
    fig.tight_layout()
    return fig


def plot_fast_share(shares, real_ranges):
    """One panel per signal, one row per text: the share of spectrum energy in the fast half for the clean original
    (grey) and the burst text (red), joined by a line; the shaded band is the range the 25 real texts cover."""
    signals = list(dict.fromkeys(shares["signal"]))
    texts = list(dict.fromkeys(shares["text"]))
    fig, axes = plt.subplots(1, len(signals), figsize=(4.4 * len(signals), 0.42 * len(texts) + 1.8), sharey=True,
                             squeeze=False)
    axes = axes[0]
    for ax, signal_name in zip(axes, signals):
        rows = shares[shares["signal"] == signal_name].set_index("text").loc[texts]
        y = np.arange(len(texts))
        low, high = real_ranges[signal_name]
        ax.axvspan(low, high, color=GRID, alpha=0.6, lw=0, label="range of the 25 real texts")
        for position, (_text, row) in zip(y, rows.iterrows()):
            ax.plot([row["fast share, clean"], row["fast share, burst"]], [position, position], color="#d6d4ce",
                    lw=1.5, zorder=2)
        ax.scatter(rows["fast share, clean"], y, s=34, color="#a8a6a0", label="clean original", zorder=3)
        ax.scatter(rows["fast share, burst"], y, s=34, color=HALLUCINATION_COLOR, label="with a hot burst", zorder=3)
        ax.set_yticks(y, [short_name(text) for text in texts], fontsize=9)
        ax.set_xlim(0, 0.7)
        ax.set_xlabel("share of energy in the fast waves", color=INK_SOFT)
        ax.set_title(signal_name, loc="left", fontsize=10, color=INK)
        clean_axes(ax, grid_axis="x")
    axes[0].invert_yaxis()
    axes[-1].legend(frameon=False, fontsize=8.5, loc="lower right")
    fig.suptitle("Does a hot burst change the rhythm of the whole text?", x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout()
    return fig
