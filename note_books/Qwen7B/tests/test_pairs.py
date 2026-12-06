import numpy as np
import pandas as pd

from src.tools.pairs import pair_table, percentile_range, two_signal_curve, typical_distance

PLACES = np.array([0., 1., 2., 10., 12., 13.])
KINDS = ["factual", "factual", "factual", "creative", "creative", "creative"]


def _table(places):
    return np.abs(places[:, None] - places[None, :])


def test_typical_distance_is_the_median_between_different_texts():
    table = _table(np.array([0., 1., 3.]))               # off the diagonal: 1, 3, 2 (each twice)
    assert typical_distance(table) == 2


def test_pair_table_adds_the_two_tables_each_in_units_of_its_typical_distance():
    a, b = _table(np.array([0., 1., 3.])), 100 * _table(np.array([0., 2., 3.]))
    combined = pair_table(a, b, typical_distance(a), typical_distance(b))
    assert np.allclose(combined, a / 2 + b / 200)        # b's typical distance is 200: it no longer dominates


def test_percentile_range_ignores_the_most_extreme_values():
    values = np.r_[np.arange(100.), 10_000.]
    low, high = percentile_range([values[:50], values[50:]])
    assert low < 2 and 98 < high < 1000


def test_two_signal_curve_keeps_only_words_both_signals_measured_and_rescales_each():
    table = pd.DataFrame({"a": [0., 5., np.nan, 10.], "b": [1., np.nan, 3., 5.]})
    curve = two_signal_curve(table, "a", "b", (0., 10.), (1., 5.))
    assert np.allclose(curve, [[0., 0.], [1., 1.]])      # rows 1 and 2 dropped; each column to 0-1 of its range
