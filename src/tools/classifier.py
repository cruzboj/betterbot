"""The chosen classifier: nearest medoid on a pair of signals. A text gets the kind whose medoid is closer (a tie goes
to factual, as in src/tools/medoid.py).

    saved classifier    everything needed to label a new text, so nothing is rebuilt: the signals, each signal's
                        typical distance and DTW window, the two medoid texts' curves, and the human texts' scores
                        (to put a new text's score on 0-100). A new text only needs its DTW to the two medoids.
"""
import json

import matplotlib.pyplot as plt
import numpy as np
from tslearn.metrics import dtw

KIND_COLORS = {"factual": "#2a78d6", "creative": "#eb6834"}     # the same as the notebooks' other figures


def save_classifier(classifier, path):
    """classifier: {signals, typical, radius, medoids, medoid curves {kind: {signal: curve}}, human ratios}."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(classifier, indent=1, default=lambda values: [float(v) for v in values]),
                    encoding="utf-8")


def load_classifier(path):
    return json.loads(path.read_text(encoding="utf-8"))


def classify(classifier, curves):
    """A new text's curves ({signal: curve}) -> its pair distance to each medoid and its label. The pair distance
    to a medoid is each signal's DTW to that medoid's curve, divided by the signal's typical distance, added."""
    to_medoid = {}
    for kind_name in ("factual", "creative"):
        to_medoid[kind_name] = sum(
            dtw(np.asarray(curves[key], dtype=float), np.asarray(classifier["medoid curves"][kind_name][key]),
                global_constraint="sakoe_chiba", sakoe_chiba_radius=classifier["radius"][key])
            / classifier["typical"][key]
            for key in classifier["signals"])
    label = "factual" if to_medoid["factual"] <= to_medoid["creative"] else "creative"
    return {"to factual medoid": float(to_medoid["factual"]), "to creative medoid": float(to_medoid["creative"]),
            "label": label}


def text_result(name, kind, row, medoids):
    """One text's row of distances to the references and the medoids' indexes -> its result."""
    to_factual, to_creative = float(row[medoids["factual"]]), float(row[medoids["creative"]])
    label = "factual" if to_factual <= to_creative else "creative"
    return {"text": name, "kind": kind, "to factual medoid": to_factual, "to creative medoid": to_creative,
            "label": label, "right": label == kind}


def plot_medoid_distances(results):
    """The classifier as it really decides, with no map distortion: each text at x = its distance to the factual
    medoid, y = its distance to the creative medoid (rows of text_result). Both axes run toward their medoid (the
    distance shrinks to the right and upward), so right = nearer the factual medoid, up = nearer the creative one.
    Below-right of the diagonal a text is labelled factual; above-left, creative. A dot on the other kind's side is a
    wrong label. Colour = real kind, hollow = fresh text, wrong texts named."""
    fig, ax = plt.subplots(figsize=(8, 7.5))
    smallest = min(results["to factual medoid"].min(), results["to creative medoid"].min())
    largest = max(results["to factual medoid"].max(), results["to creative medoid"].max())
    margin = 0.08 * (largest - smallest)
    low, high = smallest - margin, largest + margin

    # the two sides of the diagonal, tinted by the label they give
    ax.fill_between([low, high], [low, high], [high, high], color=KIND_COLORS["factual"], alpha=0.07, linewidth=0)
    ax.fill_between([low, high], [low, low], [low, high], color=KIND_COLORS["creative"], alpha=0.07, linewidth=0)
    ax.plot([low, high], [low, high], color="black", linestyle="--", linewidth=1,
            label="equal distance: the label flips")
    ax.text(0.97, 0.03, "labelled factual\n(nearer the factual medoid)", transform=ax.transAxes,
            va="bottom", ha="right", fontsize=9, color=KIND_COLORS["factual"])
    ax.text(0.03, 0.97, "labelled creative\n(nearer the creative medoid)", transform=ax.transAxes,
            va="top", ha="left", fontsize=9, color=KIND_COLORS["creative"])

    for (kind_name, group), part in results.groupby(["kind", "group"]):
        color = KIND_COLORS[kind_name]
        if group == "human":
            face = color
        else:
            face = "none"
        ax.scatter(part["to factual medoid"], part["to creative medoid"], s=40, facecolors=face, edgecolors=color,
                   linewidths=1.4, label=f"{kind_name} ({group})")

    wrong = results[~results["right"]]
    ax.scatter(wrong["to factual medoid"], wrong["to creative medoid"], s=160, facecolors="none",
               edgecolors="black", linewidths=1.2, label="wrong label")
    # each wrong text gets a number beside its ring (top to bottom); the numbers are named in a list on the right
    wrong_list = []
    group_names = {"human": "reference", "fresh": "fresh"}
    for number, (_index, row) in enumerate(wrong.sort_values("to creative medoid").iterrows(), start=1):
        point = (row["to factual medoid"], row["to creative medoid"])
        if row["label"] == "factual":           # below-right of the diagonal: number to the right, away from the line
            offset, ha = (9, -9), "left"
        else:                                   # above-left of it: number to the left
            offset, ha = (-9, 9), "right"
        ax.annotate(str(number), point, xytext=offset, textcoords="offset points", fontsize=9, fontweight="bold",
                    ha=ha, va="center")
        wrong_list.append(f"{number:>2}  {readable_name(row['text'])} ({row['kind']}, {group_names[row['group']]})")
    if wrong_list:
        ax.text(1.03, 0.47, "wrong labels:\n" + "\n".join(wrong_list), transform=ax.transAxes, va="top",
                ha="left", fontsize=8.5, family="monospace", linespacing=1.35)

    ax.set_xlim(high, low)                      # reversed: the distance shrinks toward the medoid
    ax.set_ylim(high, low)
    ax.set_aspect("equal")
    ax.set_xlabel("distance to the factual medoid  (nearer →)")
    ax.set_ylabel("distance to the creative medoid  (nearer →)")
    ax.set_title("Each text's distance to the two medoids (wrong labels circled and numbered)", pad=10)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False, fontsize=9)

    counts = []
    for group, title in [("human", "reference texts"), ("fresh", "fresh texts")]:
        part = results[results["group"] == group]
        counts.append(f"{title}: {int(part['right'].sum())}/{len(part)} right")
    ax.text(1.03, 0.62, "\n".join(counts), transform=ax.transAxes, va="top", ha="left", fontsize=10,
            fontweight="bold", linespacing=1.6)
    fig.tight_layout()
    return fig


def readable_name(text_name):
    """A text's name without its kind and source: creative_play_hamlet -> hamlet, factual_gut_fabre_spider ->
    fabre spider, creative_hp5 -> hp5."""
    words = text_name.split("_")[1:]          # without the kind
    if len(words) > 1:
        words = words[1:]                     # without the source (gut, wiki, play, poem, ...)
    return " ".join(words)


def plot_classifier_map(coordinates, results, medoid_names, fit):
    """A 2D map of the texts (coordinates: one row per row of results, e.g. from src.tools.cluster.text_map): close
    dots = small pair distance. Colour = real kind, hollow = fresh text, star = the medoid texts, wrong texts named.
    fit: how well the map keeps the real distances (src.tools.cluster.map_fit)."""
    fig, ax = plt.subplots(figsize=(9, 7.5))
    for (kind_name, group), part in results.groupby(["kind", "group"]):
        color = KIND_COLORS[kind_name]
        xy = coordinates[part.index]
        ax.scatter(xy[:, 0], xy[:, 1], s=40, label=f"{kind_name} ({group})",
                   facecolors=color if group == "human" else "none", edgecolors=color, linewidths=1.4)
    medoid_rows = results.index[results["text"].isin(medoid_names.values()) & (results["group"] == "human")]
    ax.scatter(coordinates[medoid_rows, 0], coordinates[medoid_rows, 1], marker="*", s=500, facecolors="none",
               edgecolors="black", linewidths=1.2, label="medoid")
    for row in medoid_rows:
        ax.annotate(f"{results.loc[row, 'kind']} medoid", coordinates[row], xytext=(10, -12),
                    textcoords="offset points", fontsize=9, fontweight="bold")
    for row in results.index[~results["right"]]:
        ax.annotate(results.loc[row, "text"].split("_", 1)[1], coordinates[row], xytext=(5, 5),
                    textcoords="offset points", fontsize=8)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal")
    ax.set_xlabel(f"the axes have no meaning: only the distance between dots does (map fit {fit:.2f}, 1 = perfect)")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, fontsize=9)
    fig.tight_layout()
    return fig


def plot_classifier_map_3d(coordinates, results, medoid_names, fit):
    """The same map in 3D (coordinates: 3 columns), interactive (plotly): drag to rotate, hover for a text's name.
    Colour = real kind, hollow = fresh text, diamond = the medoid texts, wrong texts named."""
    import plotly.graph_objects as go

    fig = go.Figure()
    for (kind_name, group), part in results.groupby(["kind", "group"]):
        xyz = coordinates[part.index]
        wrong_names = [t.split("_", 1)[1] if not right else "" for t, right in zip(part["text"], part["right"])]
        fig.add_trace(go.Scatter3d(
            x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2], mode="markers+text", text=wrong_names,
            textposition="top center", textfont={"size": 10}, customdata=part["text"],
            marker={"size": 6, "color": KIND_COLORS[kind_name], "symbol": "circle" if group == "human" else "circle-open",
                    "line": {"width": 2, "color": KIND_COLORS[kind_name]}},
            name=f"{kind_name} ({group})", hovertemplate="%{customdata}<extra></extra>"))
    medoid_rows = results.index[results["text"].isin(medoid_names.values()) & (results["group"] == "human")]
    fig.add_trace(go.Scatter3d(
        x=coordinates[medoid_rows, 0], y=coordinates[medoid_rows, 1], z=coordinates[medoid_rows, 2],
        mode="markers", marker={"size": 14, "symbol": "diamond-open", "color": "black"},
        customdata=[f"{results.loc[row, 'kind']} medoid: {results.loc[row, 'text']}" for row in medoid_rows],
        name="medoid", hovertemplate="%{customdata}<extra></extra>"))
    axis = {"showticklabels": False, "title": "", "showbackground": False}
    fig.update_layout(
        title=f"{int(results['right'].sum())}/{len(results)} texts labelled right (wrong ones named)<br>"
              f"<sup>close dots = similar texts; the axes have no meaning; map fit {fit:.2f} (1 = perfect). "
              f"Drag to rotate.</sup>",
        scene={"xaxis": axis, "yaxis": axis, "zaxis": axis}, width=950, height=750,
        legend={"itemsizing": "constant"}, paper_bgcolor="white")
    return fig
