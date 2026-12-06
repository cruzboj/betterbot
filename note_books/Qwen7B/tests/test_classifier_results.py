import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd

from src.tools.classifier import plot_classifier_results, text_result

MEDOIDS = {"factual": 1, "creative": 4}


def test_text_result_labels_by_the_nearer_medoid_and_says_if_it_is_right():
    row = np.array([9., 1., 9., 9., 3., 9.])                     # 1 from the factual medoid, 3 from the creative
    result = text_result("creative_x", "creative", row, MEDOIDS)
    assert result == {"text": "creative_x", "kind": "creative", "to factual medoid": 1., "to creative medoid": 3.,
                      "label": "factual", "right": False}


def test_text_result_gives_a_tie_to_factual_like_the_classifier():
    assert text_result("factual_y", "factual", np.array([0., 2., 0., 0., 2.]), MEDOIDS)["label"] == "factual"


def test_figure_has_a_dot_per_text_and_names_only_the_wrong_ones():
    results = pd.DataFrame([
        {"text": "factual_a", "group": "human", "kind": "factual", "to factual medoid": 1., "to creative medoid": 2., "right": True},
        {"text": "creative_b", "group": "human", "kind": "creative", "to factual medoid": 1., "to creative medoid": 2., "right": False},
        {"text": "creative_c", "group": "fresh", "kind": "creative", "to factual medoid": 3., "to creative medoid": 1., "right": True}])
    fig = plot_classifier_results(results, between=2., medoid_names={"factual": "factual_a", "creative": "creative_c"})
    overview, zoom = fig.axes
    assert sum(len(c.get_offsets()) for c in zoom.collections) == 3 + 1   # + the ring on the human medoid text
    shown = [t.get_text() for t in zoom.texts]
    assert "b" in shown and "a" not in shown and "c" not in shown   # only the wrong text, without its kind prefix


def test_overview_puts_each_medoid_at_zero_from_itself_and_the_gap_from_the_other():
    results = pd.DataFrame([{"text": "factual_a", "group": "human", "kind": "factual", "to factual medoid": 1.,
                             "to creative medoid": 2., "right": True}])
    fig = plot_classifier_results(results, between=2., medoid_names={"factual": "factual_a", "creative": "creative_c"})
    offsets = [tuple(xy) for c in fig.axes[0].collections for xy in c.get_offsets()]
    assert (0., 2.) in offsets and (2., 0.) in offsets             # the factual medoid, the creative medoid
