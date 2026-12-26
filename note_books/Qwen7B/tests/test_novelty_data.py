import numpy as np
import pandas as pd

from src.tools import novelty_data as nd


def test_expression_votes_counts_writers_and_share():
    r = pd.DataFrame({"gen_passage_id": ["a"] * 3, "expression": ["x y"] * 3, "annotator_id": [1, 2, 3], "novel": [1, 0, 1]})
    row = nd.expression_votes(r).iloc[0]
    assert (row.votes, row.raters) == (2, 3) and abs(row.share - 2 / 3) < 1e-9








def test_spans_and_peaks_inside_an_expression():
    text = "the cold fire burned"
    (s, e), = nd.expression_spans(text, ["cold fire"])
    rows = nd.words_inside([4, 9, 14], s, e)
    assert list(rows) == [0, 1]
    assert nd.peak([0.2, 0.9, 1.0], rows) == 0.9
    assert nd.peak([np.nan, np.nan], [0, 1], missing=0.5) == 0.5




def test_measures_and_features():
    votes = np.array([0, 0, 1, 2, 3, 0]); score = votes + 0.1
    m = nd.novelty_measures(votes, score, votes, np.ones(6, bool))
    assert m["AUC any"] == 1 and m["exact 0-3"] == 1
    V = np.zeros((6, 2, 2, 4)); S = np.ones((6, 3))
    assert nd.expression_features(V, S, [7, 14], 0, 14, True).shape == (6, 7)
    assert nd.expression_features(V, S, [7, 14], None, None, True).shape == (6, 3)


def test_one_writer_vs_others_pairs_each_judgment_with_the_rest():
    r = pd.DataFrame({"gen_passage_id": ["a"] * 3, "expression": ["x y"] * 3, "annotator_id": [1, 2, 3], "novel": [1, 0, 1]})
    t = nd.one_writer_vs_others(r)
    assert list(t.label) == [1, 0, 1] and list(t.others) == [0.5, 1.0, 0.5]


def test_story_bootstrap_auc_brackets_the_auc():
    rng = np.random.default_rng(1)
    passage = np.repeat([f"s{i}" for i in range(20)], 10)
    novel = rng.random(200) < 0.3
    score = novel + rng.normal(0, 1, 200)
    r = nd.story_bootstrap_auc(novel, score, passage, resamples=200)
    assert r["low"] <= r["AUC"] <= r["high"] and 0.5 < r["AUC"] < 1 and r["resamples"] == 200
