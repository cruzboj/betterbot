import numpy as np
import pandas as pd

from src.tools.vector_classifier import (group_ratio, group_ratio_leave_one_out, leave_one_out, log_odds,
                                         nested_leave_one_out, probability_creative, train, weights)

KINDS = ["factual"] * 5 + ["creative"] * 5
VECTORS = pd.DataFrame({"signal": [0., 1., 2., 1.5, 0.5, 8., 9., 10., 8.5, 9.5],
                        "noise": [3., 1., 4., 1., 5., 3., 1., 4., 1., 5.]},     # the same for both kinds
                       index=[f"t{i}" for i in range(10)])


def test_trained_model_gives_creative_texts_a_higher_probability():
    model = train(VECTORS, KINDS)
    probabilities = probability_creative(model, VECTORS.iloc[[0, 9]])
    assert 0 <= probabilities[0] < 0.5 < probabilities[1] <= 1
    assert weights(model, VECTORS.columns).idxmax() == "signal"


def test_leave_one_out_labels_every_text():
    results = leave_one_out(VECTORS, KINDS)
    assert list(results["text"]) == list(VECTORS.index)
    assert results["right"].all()
    assert results["P(creative)"].between(0, 1).all()


def test_leave_one_out_never_uses_the_left_out_texts_own_kind():
    flipped = list(KINDS)
    flipped[0] = "creative"                                          # mislabel text 0
    before = leave_one_out(VECTORS, KINDS).loc[0, "P(creative)"]
    after = leave_one_out(VECTORS, flipped).loc[0, "P(creative)"]
    assert np.isclose(before, after)                                 # its own label never reached its model


def test_robust_scaler_also_works():
    assert leave_one_out(VECTORS, KINDS, scaler="robust")["right"].all()


def test_nested_leave_one_out_picks_the_informative_candidate():
    candidates = {"noise only": VECTORS[["noise"]], "signal": VECTORS[["signal"]]}
    results = nested_leave_one_out(candidates, KINDS, Cs=(1.0,))
    assert list(results["text"]) == list(VECTORS.index)
    assert results["chosen"].str.startswith("signal").all()          # the noise can't win on the other texts
    assert results["right"].all()


def test_nested_leave_one_out_in_parallel_gives_the_same_result():
    candidates = {"noise only": VECTORS[["noise"]], "signal": VECTORS[["signal"]]}
    serial = nested_leave_one_out(candidates, KINDS, Cs=(0.1, 1.0))
    parallel = nested_leave_one_out(candidates, KINDS, Cs=(0.1, 1.0), n_jobs=2)
    pd.testing.assert_frame_equal(serial, parallel)


def test_log_odds_is_the_classifiers_weighted_sum():
    model = train(VECTORS, KINDS)
    assert np.allclose(log_odds(probability_creative(model, VECTORS)), model.decision_function(VECTORS.to_numpy()))
    assert log_odds([0.5])[0] == 0


def test_group_ratio_is_above_half_only_near_the_group():
    in_group = [kind == "creative" for kind in KINDS]
    new = pd.DataFrame({"signal": [0., 10.], "noise": [2.8, 2.8]})
    far, near = group_ratio(VECTORS, in_group, new)
    assert 0 <= far < 0.5 < near <= 1
    assert ((group_ratio_leave_one_out(VECTORS, in_group) > 0.5) == in_group).all()


def test_group_ratio_leave_one_out_never_uses_the_text_itself():
    in_group = np.array([kind == "creative" for kind in KINDS])
    flipped = in_group.copy()
    flipped[0] = True
    assert np.isclose(group_ratio_leave_one_out(VECTORS, in_group)[0], group_ratio_leave_one_out(VECTORS, flipped)[0])
