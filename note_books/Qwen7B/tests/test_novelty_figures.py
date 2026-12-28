import matplotlib
import numpy as np
matplotlib.use("Agg")
from src.tools.novelty_figures import plot_auc_bars


def test_auc_bars_draws_one_bar_per_method():
    ax = plot_auc_bars(["a", "b", "c"], [0.6, 0.7, 0.5], "t", note="n", highlight="b", reference=("writers", 0.64))
    assert len(ax.patches) == 3



def test_auc_explained_counts_pairs_like_sklearn():
    from sklearn.metrics import roc_auc_score
    from src.tools.novelty_figures import plot_auc_explained
    rng = np.random.default_rng(0)
    novel = rng.random(300) < 0.2; score = rng.normal(size=300) + novel
    fig, auc = plot_auc_explained(np.round(score, 1), novel, [f"expression {i}" for i in range(300)], "t")
    assert abs(auc - roc_auc_score(novel, np.round(score, 1))) < 1e-12


def test_setting_sweep_draws_one_line_per_series():
    from src.tools.novelty_figures import plot_setting_sweep
    fig = plot_setting_sweep(["16", "32", "all"], {"C 0.1": [0.7, 0.75, 0.72], "C 0.01": [0.69, 0.74, 0.73]}, "t", "x")
    assert len(fig.axes[0].lines) == 2


def test_scores_through_story_draws_every_signal_and_only_real_votes():
    import pandas as pd
    from src.tools.novelty_figures import plot_scores_through_story
    table = pd.DataFrame({"a": [1, np.nan, 3], "b": [2, 2, 2]})
    fig = plot_scores_through_story({"plain": table, "relative": table}, [0, np.nan, 2], ["x", "y", "z"], "t")
    assert len(fig.axes) == 2
    lines = {line.get_label(): line.get_ydata() for line in fig.axes[0].lines}
    assert list(lines) == ["a", "b", "annotators' votes"]
    np.testing.assert_array_equal(lines["annotators' votes"], [0, np.nan, 2])
    np.testing.assert_array_equal(lines["a"], [1, 3])          # connected over the missing score
    some = plot_scores_through_story({"plain": table}, [0, 1, 2], ["x", "y", "z"], "t", numbers=[4, 9, 12])
    assert [label.get_text() for label in some.axes[0].get_xticklabels()] == ["x  4", "y  9", "z  12"]
    apart = plot_scores_through_story({"plain": table}, [0, 1, 2], ["x", "y", "z"], "t", spread=0.2)
    np.testing.assert_allclose(apart.axes[0].lines[0].get_ydata(), [1.1, 3.1])
    np.testing.assert_allclose(apart.axes[0].lines[1].get_ydata(), [1.9, 1.9, 1.9])
