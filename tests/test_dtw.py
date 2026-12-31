import numpy as np
import pytest

from src.tools.dtw import dtw_to_references, saved_dtw_table, window_radius

FLAT = np.zeros(12)
WAVE = np.array([0., 5., 0., 5., 0., 5., 0., 5., 0., 5., 0., 5.])


def test_window_radius_is_a_share_of_the_median_length_and_at_least_1():
    assert window_radius([np.zeros(100), np.zeros(200), np.zeros(300)], 0.1) == 20
    assert window_radius([np.zeros(3)], 0.1) == 1


def test_dtw_to_references_is_zero_for_an_identical_curve():
    table = dtw_to_references([WAVE], [FLAT, WAVE], window_share=0.1)
    assert table.shape == (1, 2) and table[0, 1] == pytest.approx(0) and table[0, 0] > 0


def test_saved_dtw_table_is_computed_once_then_read_back_in_the_order_asked(tmp_path):
    curves = [np.array([0., 1., 2.]), np.array([5., 5., 5., 5.])]
    path = tmp_path / "table.csv"
    first = saved_dtw_table(path, curves, ["a", "b"], curves, ["a", "b"], window_share=0.1)
    again = saved_dtw_table(path, None, ["b", "a"], None, ["b", "a"])     # no curves: must come from the file
    assert np.allclose(again, first[::-1, ::-1])


def test_saved_dtw_table_needs_the_window_share_when_it_has_to_compute(tmp_path):
    with pytest.raises(ValueError):
        saved_dtw_table(tmp_path / "missing.csv", [WAVE], ["a"], [WAVE], ["a"])


def test_saved_dtw_table_without_references_compares_the_texts_with_each_other(tmp_path):
    curves = [np.array([0., 1., 2.]), np.array([5., 5., 5., 5.])]
    square = saved_dtw_table(tmp_path / "square.csv", curves, ["a", "b"], window_share=0.1)
    assert square.shape == (2, 2) and square[0, 0] == pytest.approx(0) and square[0, 1] > 0
    again = saved_dtw_table(tmp_path / "square.csv", None, ["b", "a"])
    assert np.allclose(again, square[::-1, ::-1])
