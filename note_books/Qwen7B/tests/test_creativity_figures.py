import matplotlib

matplotlib.use("Agg")

import pandas as pd

SCORES = pd.DataFrame({"text": ["factual_a", "creative_b", "factual_a_manual"], "kind": ["factual", "creative", "factual"],
                       "ratio": [0.2, 0.8, 0.5]})


def test_human_scores_has_one_panel_with_one_dot_per_text():
    from src.tools.creativity_figures import plot_human_scores
    fig = plot_human_scores(SCORES.iloc[:2])
    assert len(fig.axes) == 1
    assert sum(len(c.get_offsets()) for c in fig.axes[0].collections) == 2


def test_hallucinated_scores_draws_one_arrow_per_original_and_version():
    from src.tools.creativity_figures import plot_hallucinated_scores
    fig = plot_hallucinated_scores(SCORES.set_index("text"), [("factual_a", "factual_a_manual", "manual")])
    assert len(fig.axes) == 1
    assert len(fig.axes[0].texts) == 1                              # the arrow is an annotation
    assert fig.axes[0].get_yticklabels()[0].get_text() == "manual: a"

