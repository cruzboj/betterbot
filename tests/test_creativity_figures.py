import matplotlib

matplotlib.use("Agg")

import pandas as pd

SCORES = pd.DataFrame({"text": ["factual_a", "creative_b", "factual_a_manual"], "kind": ["factual", "creative", "factual"],
                       "score": [20., 80., 50.]})


def test_human_scores_has_one_panel_with_one_dot_per_text():
    from src.tools.creativity_figures import plot_human_scores
    fig = plot_human_scores(SCORES.iloc[:2])
    assert len(fig.axes) == 1
    assert sum(len(c.get_offsets()) for c in fig.axes[0].collections) == 2


def test_human_scores_runs_from_0_to_100_with_the_flip_at_50():
    from src.tools.creativity_figures import plot_human_scores
    ax = plot_human_scores(SCORES.iloc[:2]).axes[0]
    low, high = ax.get_xlim()
    assert low < 0 < 100 < high < 110
    assert [line.get_xdata()[0] for line in ax.lines] == [50]


EDITS = pd.DataFrame({
    "text": ["factual_a", "factual_a_manual", "creative_b", "creative_b_manual", "factual_c", "factual_c_auto"],
    "kind": ["factual", "factual", "creative", "creative", "factual", "factual"],
    "score": [40., 45., 60., 57., 48., 53.]}).set_index("text")
EDIT_VERSIONS = [("factual_a", "factual_a_manual", "manual"), ("creative_b", "creative_b_manual", "manual"),
                 ("factual_c", "factual_c_auto", "automatic")]


MEDIANS = {"factual": 30., "creative": 70.}


def _arrows(ax):
    """(start, end) x of each arrow, top to bottom."""
    arrows = [a for a in ax.texts if hasattr(a, "arrow_patch") and a.arrow_patch is not None]
    return [(round(a.xyann[0], 6), round(a.xy[0], 6)) for a in sorted(arrows, key=lambda a: a.xy[1])]


def test_hallucinated_scores_draws_an_arrow_from_the_original_score_to_the_hallucinated_one():
    from src.tools.creativity_figures import plot_hallucinated_scores
    ax = plot_hallucinated_scores(EDITS, EDIT_VERSIONS, MEDIANS).axes[0]
    assert sorted(_arrows(ax)) == [(40., 45.), (48., 53.), (60., 57.)]
    dots = sorted(float(x) for c in ax.collections for x, _y in c.get_offsets())
    assert dots == [40., 48., 60.]                              # a dot where each original sits


def test_hallucinated_scores_keeps_creative_before_factual_inside_each_type():
    from src.tools.creativity_figures import plot_hallucinated_scores
    ax = plot_hallucinated_scores(EDITS, EDIT_VERSIONS, MEDIANS).axes[0]
    labels = [label.get_text() for label in ax.get_yticklabels()]
    assert labels.index("b") < labels.index("a")                # manual: creative b first, then factual a


def test_hallucinated_scores_marks_a_version_whose_label_flips():
    from src.tools.creativity_figures import plot_hallucinated_scores
    ax = plot_hallucinated_scores(EDITS, EDIT_VERSIONS, MEDIANS).axes[0]
    labels = [label.get_text() for label in ax.get_yticklabels()]
    assert "c (label flips)" in labels                          # 48 -> 53 crosses 50


def test_hallucinated_scores_marks_the_typical_factual_and_creative_text_and_the_flip():
    from src.tools.creativity_figures import plot_hallucinated_scores
    ax = plot_hallucinated_scores(EDITS, EDIT_VERSIONS, MEDIANS).axes[0]
    lines = sorted(line.get_xdata()[0] for line in ax.lines)
    assert lines == [30., 50., 70.]


def test_hallucinated_scores_writes_each_change_in_points_beside_its_arrow():
    from src.tools.creativity_figures import plot_hallucinated_scores
    ax = plot_hallucinated_scores(EDITS, EDIT_VERSIONS, MEDIANS).axes[0]
    texts = [t.get_text() for t in ax.texts]
    assert "+5" in texts and "-3" in texts


def test_hallucinated_scores_draws_no_arrow_for_a_move_under_one_point():
    from src.tools.creativity_figures import plot_hallucinated_scores
    still = pd.DataFrame({"text": ["factual_d", "factual_d_manual"], "kind": ["factual", "factual"],
                          "score": [40., 40.3]}).set_index("text")
    ax = plot_hallucinated_scores(still, [("factual_d", "factual_d_manual", "manual")], MEDIANS).axes[0]
    assert _arrows(ax) == []
    assert "0" in [t.get_text() for t in ax.texts]


def test_human_scores_can_draw_on_a_given_panel():
    import matplotlib.pyplot as plt
    from src.tools.creativity_figures import plot_human_scores
    fig, (top, bottom) = plt.subplots(2, 1)
    returned = plot_human_scores(SCORES.iloc[:2], ax=bottom)
    assert returned is fig
    assert sum(len(c.get_offsets()) for c in bottom.collections) == 2
    assert len(top.collections) == 0


RATIOS = {"classifier 1": pd.DataFrame({"kind": ["factual", "creative"], "ratio": [0.46, 0.57]}),
          "classifier 2": pd.DataFrame({"kind": ["factual", "creative"], "ratio": [0.49, 0.51]})}


def test_human_ratios_draws_one_panel_per_classifier_at_the_raw_ratio_on_one_shared_axis():
    from src.tools.creativity_figures import plot_human_ratios
    fig = plot_human_ratios(RATIOS)
    assert len(fig.axes) == 2
    for ax, table in zip(fig.axes, RATIOS.values()):
        dots = sorted(round(float(x), 6) for c in ax.collections for x, _y in c.get_offsets())
        assert dots == sorted(table["ratio"])                   # no stretching: the dot is the ratio itself
        assert [line.get_xdata()[0] for line in ax.lines] == [0.5]
    assert fig.axes[0].get_xlim() == fig.axes[1].get_xlim()     # same scale, so the spreads can be compared
    low, high = fig.axes[0].get_xlim()
    assert low < 0.46 and high > 0.57
