"""Per-text results of the chosen classifier: nearest medoid on one distance table (e.g. the signal pair).
A text gets the kind whose medoid is closer (a tie goes to factual, as in src/tools/medoid.py)."""
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

KIND_COLORS = {"factual": "#2a78d6", "creative": "#eb6834"}     # the same as the notebooks' other figures


def text_result(name, kind, row, medoids):
    """One text's row of distances to the references and the medoids' indexes -> its result."""
    to_factual, to_creative = float(row[medoids["factual"]]), float(row[medoids["creative"]])
    label = "factual" if to_factual <= to_creative else "creative"
    return {"text": name, "kind": kind, "to factual medoid": to_factual, "to creative medoid": to_creative,
            "label": label, "right": label == kind}


def _texts(ax, results, size):
    for (kind_name, group), part in results.groupby(["kind", "group"]):
        color = KIND_COLORS[kind_name]
        ax.scatter(part["to factual medoid"], part["to creative medoid"], s=size, label=f"{kind_name} ({group})",
                   facecolors=color if group == "human" else "none", edgecolors=color, linewidths=1.4)


def _score_lines(ax, scores):
    """Lines of equal creativity score (ratio = x / (x + y)): straight lines through 0, labelled where they leave."""
    (_x0, x_max), (_y0, y_max) = ax.get_xlim(), ax.get_ylim()
    for score in scores:
        slope = (1 - score) / score
        x, y = (x_max, x_max * slope) if x_max * slope <= y_max else (y_max / slope, y_max)
        ax.plot([0, x], [0, y], color="grey", linewidth=0.8, linestyle="--" if score == 0.5 else ":")
        ax.annotate(f"score {score:g}", (x, y), xytext=(2, 2), textcoords="offset points", fontsize=8, color="grey")


def plot_classifier_results(results, between, medoid_names):
    """Left: the whole picture from 0, with the two medoids (each 0 from itself and `between` from the other).
    Right: the texts up close. A dot per text (columns: text, group, kind, to factual medoid, to creative medoid,
    right); colour = real kind, hollow = fresh text, wrong texts named. Dashed line = score 0.5: above it a text is
    closer to the factual medoid and labelled factual. medoid_names: {kind: text name of its medoid}."""
    fig, (overview, zoom) = plt.subplots(1, 2, figsize=(15, 7))
    low = min(results["to factual medoid"].min(), results["to creative medoid"].min()) - 0.03
    high = max(results["to factual medoid"].max(), results["to creative medoid"].max()) + 0.03

    _texts(overview, results, size=14)
    for kind_name, place, offset in [("factual", (0., between), (14, 0)), ("creative", (between, 0.), (0, 22))]:
        overview.scatter(*place, marker="*", s=400, color=KIND_COLORS[kind_name], edgecolors="black", zorder=3,
                         clip_on=False)
        overview.annotate(f"{kind_name} medoid\n({medoid_names[kind_name].split('_', 1)[1]})", place,
                          xytext=offset, textcoords="offset points", va="center",
                          ha="left" if kind_name == "factual" else "center", fontsize=9)
    overview.add_patch(Rectangle((low, low), high - low, high - low, fill=False, color="black", linewidth=0.8))
    overview.set_xlim(0, high * 1.15)
    overview.set_ylim(0, high * 1.15)
    _score_lines(overview, [0.25, 0.5, 0.75])
    overview.set_title(f"The whole picture: the medoids are {between:.2f} apart\n(box = the right panel)", pad=18)

    _texts(zoom, results, size=34)
    for _i, wrong in results[~results["right"]].iterrows():
        zoom.annotate(wrong["text"].split("_", 1)[1], (wrong["to factual medoid"], wrong["to creative medoid"]),
                      xytext=(4, 4), textcoords="offset points", fontsize=8)
    medoid_texts = results[results["text"].isin(medoid_names.values()) & (results["group"] == "human")]
    zoom.scatter(medoid_texts["to factual medoid"], medoid_texts["to creative medoid"], marker="*", s=300,
                 facecolors="none", edgecolors="black", label="a medoid text (scored by the others)")
    zoom.set_xlim(low, high)
    zoom.set_ylim(low, high)
    _score_lines(zoom, [0.48, 0.5, 0.52])
    zoom.text(0.03, 0.97, "labelled factual", transform=zoom.transAxes, va="top", color="grey")
    zoom.text(0.97, 0.03, "labelled creative", transform=zoom.transAxes, ha="right", color="grey")
    zoom.set_title("The texts up close", pad=18)
    zoom.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, fontsize=9)

    for ax in (overview, zoom):
        ax.set_xlabel("distance to the factual medoid")
        ax.set_ylabel("distance to the creative medoid")
        ax.set_aspect("equal")
    fig.tight_layout()
    return fig
