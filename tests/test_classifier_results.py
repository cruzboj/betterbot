import matplotlib
import matplotlib.collections

matplotlib.use("Agg")

import numpy as np
import pytest
import pandas as pd

from src.tools.classifier import plot_classifier_map, text_result

MEDOIDS = {"factual": 1, "creative": 4}


def test_text_result_labels_by_the_nearer_medoid_and_says_if_it_is_right():
    row = np.array([9., 1., 9., 9., 3., 9.])                     # 1 from the factual medoid, 3 from the creative
    result = text_result("creative_x", "creative", row, MEDOIDS)
    assert result == {"text": "creative_x", "kind": "creative", "to factual medoid": 1., "to creative medoid": 3.,
                      "label": "factual", "right": False}


def test_text_result_gives_a_tie_to_factual_like_the_classifier():
    assert text_result("factual_y", "factual", np.array([0., 2., 0., 0., 2.]), MEDOIDS)["label"] == "factual"


RESULTS = pd.DataFrame([
    {"text": "factual_a", "group": "human", "kind": "factual", "right": True},
    {"text": "creative_b", "group": "human", "kind": "creative", "right": False},
    {"text": "creative_c", "group": "fresh", "kind": "creative", "right": True}])
COORDINATES = np.array([[0., 0.], [1., 0.], [2., 1.]])


def test_map_has_a_dot_per_text_and_names_only_the_wrong_ones():
    fig = plot_classifier_map(COORDINATES, RESULTS, {"factual": "factual_a", "creative": "creative_b"}, fit=0.9)
    ax = fig.axes[0]
    dots = [tuple(xy) for c in ax.collections for xy in c.get_offsets()]
    assert all(tuple(xy) in dots for xy in COORDINATES)
    shown = [t.get_text() for t in ax.texts]
    assert [t for t in shown if "medoid" not in t] == ["b"]        # only the wrong text, without its kind prefix


def test_map_marks_the_two_medoid_texts_with_a_star():
    fig = plot_classifier_map(COORDINATES, RESULTS, {"factual": "factual_a", "creative": "creative_b"}, fit=0.9)
    stars = [c for c in fig.axes[0].collections if c.get_label() == "medoid"]
    assert sorted(tuple(xy) for c in stars for xy in c.get_offsets()) == [(0., 0.), (1., 0.)]


def test_3d_map_has_every_text_once_plus_the_two_medoids_and_names_the_wrong_ones():
    from src.tools.classifier import plot_classifier_map_3d
    coordinates = np.array([[0., 0., 0.], [1., 0., 0.], [2., 1., 1.]])
    fig = plot_classifier_map_3d(coordinates, RESULTS, {"factual": "factual_a", "creative": "creative_b"}, fit=0.9)
    dots = [trace for trace in fig.data if trace.name != "medoid"]
    assert sum(len(trace.x) for trace in dots) == 3
    medoid = next(trace for trace in fig.data if trace.name == "medoid")
    assert sorted(zip(medoid.x, medoid.y, medoid.z)) == [(0., 0., 0.), (1., 0., 0.)]
    shown = [label for trace in dots for label in trace.text if label]
    assert shown == ["b"]


SAVED = {"signals": ["a", "b"], "typical": {"a": 2., "b": 1.}, "radius": {"a": 1, "b": 1},
         "medoids": {"factual": "factual_m", "creative": "creative_m"},
         "medoid curves": {"factual": {"a": [0., 0., 0.], "b": [1., 1., 1.]},
                           "creative": {"a": [4., 4., 4.], "b": [3., 3., 3.]}},
         "human ratios": [0.4, 0.5, 0.6]}


def test_a_saved_classifier_comes_back_the_same(tmp_path):
    from src.tools.classifier import load_classifier, save_classifier
    save_classifier(SAVED, tmp_path / "classifier.json")
    assert load_classifier(tmp_path / "classifier.json") == SAVED


def test_classify_adds_each_signals_dtw_to_a_medoid_in_typical_units_and_takes_the_nearer():
    from tslearn.metrics import dtw
    from src.tools.classifier import classify
    curves = {"a": np.array([0., 0., 1.]), "b": np.array([1., 1., 1.])}
    result = classify(SAVED, curves)
    to_factual = dtw(curves["a"], [0., 0., 0.]) / 2. + dtw(curves["b"], [1., 1., 1.]) / 1.
    to_creative = dtw(curves["a"], [4., 4., 4.]) / 2. + dtw(curves["b"], [3., 3., 3.]) / 1.
    assert result["to factual medoid"] == pytest.approx(to_factual)
    assert result["to creative medoid"] == pytest.approx(to_creative)
    assert result["label"] == "factual"


DISTANCES = pd.DataFrame([
    {"text": "factual_a", "group": "human", "kind": "factual", "to factual medoid": 1., "to creative medoid": 2.,
     "label": "factual", "right": True},
    {"text": "creative_b", "group": "human", "kind": "creative", "to factual medoid": 1., "to creative medoid": 3.,
     "label": "factual", "right": False},
    {"text": "creative_c", "group": "fresh", "kind": "creative", "to factual medoid": 3., "to creative medoid": 1.,
     "label": "creative", "right": True}])


def test_medoid_distance_figure_puts_each_text_at_its_two_distances_and_names_the_wrong_ones():
    from src.tools.classifier import plot_medoid_distances
    ax = plot_medoid_distances(DISTANCES).axes[0]
    scatters = [c for c in ax.collections
                if isinstance(c, matplotlib.collections.PathCollection) and c.get_label() != "wrong label"]
    dots = sorted(tuple(xy) for c in scatters for xy in c.get_offsets())
    assert dots == [(1., 2.), (1., 3.), (3., 1.)]                 # x = to factual medoid, y = to creative medoid
    shown = [t.get_text() for t in ax.texts]
    assert "1" in shown                                           # the wrong text is numbered on the plot
    assert "1  b (creative, reference)" in " ".join(shown)        # and named in the list on the right
    assert "a (" not in " ".join(shown)


def test_medoid_distance_figure_draws_the_line_where_the_label_flips():
    from src.tools.classifier import plot_medoid_distances
    ax = plot_medoid_distances(DISTANCES).axes[0]
    boundary = [line for line in ax.lines if line.get_label() == "equal distance: the label flips"]
    x, y = boundary[0].get_data()
    assert np.allclose(x, y)                                     # the diagonal: as far from both medoids


def test_medoid_distance_figure_axes_run_toward_the_medoids():
    from src.tools.classifier import plot_medoid_distances
    ax = plot_medoid_distances(DISTANCES).axes[0]
    assert ax.xaxis_inverted() and ax.yaxis_inverted()           # right = nearer the factual medoid, up = creative


def test_medoid_distance_figure_outlines_the_wrong_texts():
    from src.tools.classifier import plot_medoid_distances
    ax = plot_medoid_distances(DISTANCES).axes[0]
    rings = [c for c in ax.collections if c.get_label() == "wrong label"]
    assert [tuple(xy) for c in rings for xy in c.get_offsets()] == [(1., 3.)]


def test_medoid_distance_figure_names_wrong_texts_without_kind_or_source():
    from src.tools.classifier import plot_medoid_distances
    results = DISTANCES.copy()
    results.loc[1, "text"] = "creative_play_hamlet"
    shown = " ".join(t.get_text() for t in plot_medoid_distances(results).axes[0].texts)
    assert "hamlet (creative" in shown


def test_medoid_distance_figure_counts_right_references_and_fresh_texts_separately():
    from src.tools.classifier import plot_medoid_distances
    fig = plot_medoid_distances(DISTANCES)
    shown = " ".join(t.get_text() for t in fig.texts + fig.axes[0].texts)
    assert "reference texts: 1/2 right" in shown and "fresh texts: 1/1 right" in shown
