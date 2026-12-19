import numpy as np

from src.tools.distance_classifier import (distance_vectors, fit_centres, leave_one_out, medoid, probability_creative,
                                           train, typical_distance, weights)

# 8 texts on a line: factual near 0, creative near 10; a second signal is pure noise
PLACES = np.array([0., 1., 2., 3., 10., 11., 12., 13.])
KINDS = ["factual"] * 4 + ["creative"] * 4
NAMES = [f"t{i}" for i in range(8)]


def _table(places):
    return np.abs(places[:, None] - places[None, :])


def _tables():
    noise = np.array([5., 1., 7., 3., 2., 8., 4., 6.])
    return {"good": _table(PLACES), "noise": _table(noise)}


def test_medoid_is_the_member_closest_to_the_others():
    assert medoid(_table(PLACES), [0, 1, 2]) == 1
    assert medoid(_table(PLACES), [4, 5, 6, 7]) == 5          # 5 and 6 tie; the first is kept


def test_typical_distance_uses_only_the_given_rows_and_skips_the_diagonal():
    assert typical_distance(_table(PLACES), [0, 1, 3]) == 2    # distances 1, 3, 2


def test_centres_come_from_the_training_rows_only():
    centres = fit_centres(_tables(), KINDS, rows=[0, 2, 3, 4, 5, 6, 7])
    assert centres["good"]["factual"] != 1                     # row 1 is left out, so it cannot be a medoid
    assert centres["good"]["factual"] in (0, 2, 3)


def test_distance_vectors_are_in_units_of_the_typical_distance():
    tables = {"good": _table(PLACES)}
    centres = {"good": {"factual": 1, "creative": 5, "typical": 2.0}}
    vectors = distance_vectors(tables, centres, rows=[0, 6])
    assert list(vectors.columns) == ["good to factual", "good to creative"]
    assert np.allclose(vectors.loc[0], [0.5, 5.5])             # |0-1|/2, |0-11|/2
    assert np.allclose(vectors.loc[6], [5.5, 0.5])


def test_trained_model_gives_creative_texts_a_higher_probability():
    trained = train(_tables(), KINDS, rows=list(range(8)))
    probabilities = probability_creative(trained, _tables(), [0, 7])
    assert 0 <= probabilities[0] < 0.5 < probabilities[1] <= 1
    assert len(weights(trained)) == 4                          # 2 signals x 2 centres


def test_leave_one_out_labels_every_text_without_it():
    results = leave_one_out(_tables(), NAMES, KINDS)
    assert list(results["text"]) == NAMES
    assert results["right"].all()
    assert results["P(creative)"].between(0, 1).all()
