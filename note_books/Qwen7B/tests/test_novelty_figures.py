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
