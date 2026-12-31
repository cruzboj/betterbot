import numpy as np

from src.tools.medoid import kind_medoids, medoid_labels, medoid_leave_one_out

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


def _brute_force_nested(tables, kinds):
    """The slow, obvious version: for each text, run the plain leave-one-out on the other texts for every candidate,
    keep the candidate with the most right (first in name order on a tie), then label the text with it."""
    labels, chosen = [], []
    for row_number in range(len(kinds)):
        others = [r for r in range(len(kinds)) if r != row_number]
        other_kinds = [kinds[r] for r in others]
        best_name, best_right = None, -1
        for name in sorted(tables):
            sub = np.asarray(tables[name])[np.ix_(others, others)]
            right = sum(g == k for g, k in zip(medoid_leave_one_out(sub, other_kinds), other_kinds))
            if right > best_right:
                best_name, best_right = name, right
        medoids = kind_medoids(tables[best_name], kinds, leave_out=row_number)
        to_factual = tables[best_name][row_number][medoids["factual"]]
        to_creative = tables[best_name][row_number][medoids["creative"]]
        labels.append("factual" if to_factual <= to_creative else "creative")
        chosen.append(best_name)
    return labels, chosen


def test_nested_leave_one_out_picks_the_candidate_without_the_text_it_labels():
    from src.tools.medoid import nested_leave_one_out
    rng = np.random.default_rng(0)
    kinds = ["factual"] * 6 + ["creative"] * 6
    tables = {}
    for name in ["a", "b", "c"]:
        places = np.r_[rng.normal(0, 1, 6), rng.normal(1.5, 1, 6)]          # overlapping kinds: imperfect tables
        tables[name] = np.abs(places[:, None] - places[None, :])
    assert nested_leave_one_out(tables, kinds) == _brute_force_nested(tables, kinds)


# creative texts in two far-apart groups (around -10 and around 10); factual texts in the middle
SPLIT_PLACES = np.array([0., 1., 2., -10., -11., 10., 11.])
SPLIT_TABLE = np.abs(SPLIT_PLACES[:, None] - SPLIT_PLACES[None, :])
SPLIT_KINDS = ["factual", "factual", "factual", "creative", "creative", "creative", "creative"]


def test_one_medoid_per_kind_misses_a_second_group_of_the_kind():
    assert medoid_leave_one_out(SPLIT_TABLE, SPLIT_KINDS) != SPLIT_KINDS


def test_group_medoids_find_each_group_of_a_kind():
    from src.tools.medoid import group_medoid_leave_one_out
    assert group_medoid_leave_one_out(SPLIT_TABLE, SPLIT_KINDS, groups=2) == SPLIT_KINDS


def test_one_group_per_kind_is_the_plain_medoid_classifier():
    from src.tools.medoid import group_medoid_leave_one_out
    rng = np.random.default_rng(1)
    places = np.r_[rng.normal(0, 1, 8), rng.normal(1, 1, 8)]
    table = np.abs(places[:, None] - places[None, :])
    kinds = ["factual"] * 8 + ["creative"] * 8
    assert group_medoid_leave_one_out(table, kinds, groups=1) == medoid_leave_one_out(table, kinds)


def test_group_medoid_labels_uses_the_groups_of_all_references():
    from src.tools.medoid import group_medoid_labels
    new_vs_references = np.abs(np.array([[12.], [-12.], [1.5]]) - SPLIT_PLACES[None, :])
    assert group_medoid_labels(new_vs_references, SPLIT_TABLE, SPLIT_KINDS, groups=2) == ["creative", "creative",
                                                                                         "factual"]
