import numpy as np
from scipy.stats import spearmanr

from src.tools.novelty_scorer import NoveltyScorer


def made_up_expressions(n=600, seed=0):
    """Vector of 20 numbers + 2 signals; the chance one writer says novel rises with signal 0 and vector column 3."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 22))
    p = 1 / (1 + np.exp(-(-2.5 + 1.2 * X[:, 20] + 1.0 * X[:, 3])))
    return X, rng.binomial(3, p)


def test_scores_follow_the_votes_and_stay_between_0_and_3():
    X, votes = made_up_expressions()
    m = NoveltyScorer(n_vector=20, n_components=10, C=1.0).fit(X[:400], votes[:400])
    score = m.predict_score(X[400:])
    assert score.min() >= 0 and score.max() <= 3
    assert spearmanr(score, votes[400:])[0] > 0.3


def test_predict_gives_0_to_3_with_about_the_training_spread():
    X, votes = made_up_expressions()
    m = NoveltyScorer(n_vector=20, n_components=10).fit(X, votes)
    labels = m.predict(X)
    assert set(labels) <= {0, 1, 2, 3}
    assert abs(np.mean(labels == 0) - np.mean(votes == 0)) < 0.05


def test_signals_only_and_vector_only_both_work():
    X, votes = made_up_expressions()
    assert NoveltyScorer(n_vector=0).fit(X[:, 20:], votes).predict(X[:, 20:]).shape == (600,)
    assert NoveltyScorer(n_vector=None, n_components=5).fit(X[:, :20], votes).predict(X[:, :20]).shape == (600,)


def test_binomial_rows_and_cut_points():
    from src.tools.novelty_scorer import binomial_rows, cut_points
    rows, said, weight = binomial_rows(np.zeros((2, 3)), [1, 3])
    assert rows.shape == (4, 3) and list(said) == [1, 1, 0, 0] and list(weight) == [1, 3, 2, 0]
    cuts = cut_points(np.arange(10.0), [0] * 7 + [1, 2, 3])
    assert np.searchsorted(cuts, np.arange(10.0), side="right").tolist() == [0] * 7 + [1, 2, 3]


def test_words_only_learns_a_novel_word():
    from src.tools.novelty_scorer import words_only_scores
    train = ["burning ice"] * 20 + ["the day"] * 20
    score, label = words_only_scores(train, [3] * 20 + [0] * 20, ["burning ice", "the day"])
    assert score[0] > score[1] and set(label) <= {0, 1, 2, 3}


def test_no_pca_keeps_the_whole_vector():
    X, votes = made_up_expressions()
    m = NoveltyScorer(n_vector=20, n_components=None).fit(X, votes)
    assert m.model_[0].transform(X).shape[1] == 22
