import numpy as np

from analysis.medoid import kind_medoids, medoid_labels, medoid_leave_one_out

# 5 texts on a line at 0, 1, 2 (factual) and 10, 12 (creative); distance = gap between them
PLACES = np.array([0., 1., 2., 10., 12.])
TABLE = np.abs(PLACES[:, None] - PLACES[None, :])
KINDS = ["factual", "factual", "factual", "creative", "creative"]


def test_kind_medoids_is_the_text_closest_to_the_rest_of_its_kind():
    assert kind_medoids(TABLE, KINDS) == {"factual": 1, "creative": 3}     # creative tie 10 vs 12: first one


def test_kind_medoids_never_picks_the_left_out_text():
    assert kind_medoids(TABLE, KINDS, leave_out=1)["factual"] in (0, 2)


def test_leave_one_out_labels_each_text_by_the_nearer_medoid_of_the_others():
    # text 4 (at 12): without it the creative medoid is text 3 (at 10), nearer than the factual one -> creative
    assert medoid_leave_one_out(TABLE, KINDS) == KINDS


def test_leave_one_out_can_be_wrong_when_a_text_sits_closer_to_the_other_kind():
    places = np.array([0., 1., 2., 7., 20., 21.])
    table = np.abs(places[:, None] - places[None, :])
    kinds = ["factual", "factual", "factual", "creative", "creative", "creative"]
    assert medoid_leave_one_out(table, kinds)[3] == "factual"               # 7 is nearer 1 than 21


def test_medoid_labels_uses_the_medoids_of_all_references():
    new_vs_references = np.abs(np.array([[3.], [9.]]) - PLACES[None, :])
    assert medoid_labels(new_vs_references, TABLE, KINDS) == ["factual", "creative"]



def test_saved_dtw_table_is_computed_once_then_read_back(tmp_path):
    from analysis.classify import saved_dtw_table
    curves = [np.array([0., 1., 2.]), np.array([5., 5., 5., 5.])]
    path = tmp_path / "table.csv"
    first = saved_dtw_table(path, curves, ["a", "b"], curves, ["a", "b"])
    again = saved_dtw_table(path, None, ["b"], None, ["a", "b"])           # no curves: must come from the file
    assert first.shape == (2, 2) and np.allclose(again, first[1:])
