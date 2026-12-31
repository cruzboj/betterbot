import numpy as np
import pandas as pd

from src.tools.curveball import after_effect, mirror_effect, surprisal_matches, tokens_within


def _tokens(pieces, surprisals):
    rows, place = [], 0
    for piece, value in zip(pieces, surprisals):
        rows.append({"token": piece, "char_start": place, "char_end": place + len(piece), "surprisal": value})
        place += len(piece)
    return pd.DataFrame(rows)


ORIGINAL = _tokens(["The", " capital", " is", " Paris", ".", " It", " is", " big"], [np.nan, 1, 1, 2, 1, 3, 1, 2])
EDITED = _tokens(["The", " capital", " is", " London", ".", " It", " is", " big"], [np.nan, 1, 1, 9, 4, 5, 1, 2])
END_ORIGINAL, END_EDITED = len("The capital is Paris"), len("The capital is London")


def test_after_effect_is_edited_minus_original_token_by_token_after_the_edit():
    assert after_effect(EDITED, ORIGINAL, END_EDITED, END_ORIGINAL, "surprisal") == [3, 2, 0, 0]


def test_after_effect_stops_at_count_tokens():
    assert after_effect(EDITED, ORIGINAL, END_EDITED, END_ORIGINAL, "surprisal", count=2) == [3, 2]


def test_after_effect_stops_where_the_texts_part_again_at_the_next_edit():
    edited = _tokens(["The", " capital", " is", " London", ".", " It", " was", " big"], [np.nan, 1, 1, 9, 4, 5, 7, 2])
    assert after_effect(edited, ORIGINAL, END_EDITED, END_ORIGINAL, "surprisal") == [3, 2]


def test_tokens_within_gives_the_tokens_of_the_edit_with_their_leading_space():
    assert list(tokens_within(EDITED, len("The capital is "), END_EDITED)["token"]) == [" London"]


def test_mirror_effect_is_each_token_after_minus_the_token_as_far_before():
    values = [np.nan, 1., 2., 9., 4., 6., 1.]
    assert mirror_effect(values, 3, count=10) == [2., 5.]      # 4-2, 6-1; the 3rd has the empty first token as mirror
    assert mirror_effect(values, 3, count=1) == [2.]


def test_surprisal_matches_finds_every_token_within_half_a_bit_of_the_target():
    tables = {"a": ORIGINAL, "b": EDITED}
    assert surprisal_matches(tables, 4.4) == [("b", 4)]
    assert surprisal_matches(tables, 2.0, width=0.5) == [("a", 3), ("a", 7), ("b", 7)]


def test_mirror_effect_of_a_several_token_word_counts_after_its_last_token_and_before_its_first():
    values = [1., 2., 9., 9., 4., 6.]
    assert mirror_effect(values, 2, last=3) == [2., 5.]       # 4-2, 6-1


def test_window_gives_both_texts_around_the_edit_with_the_wrong_word_at_0():
    from src.tools.curveball import window
    edit = {"char edited": len("The capital is "), "end edited": END_EDITED,
            "char original": len("The capital is "), "end original": END_ORIGINAL}
    edited, original = window(EDITED, ORIGINAL, edit, "surprisal", before=2, after=3)
    assert edited == {-2: 1, -1: 1, 0: 9, 1: 4, 2: 5, 3: 1}
    assert original == {-2: 1, -1: 1, 0: 2, 1: 1, 2: 3, 3: 1}


def test_window_stops_where_the_texts_differ_on_either_side():
    from src.tools.curveball import window
    edited = _tokens(["The", " city", " is", " London", ".", " It", " was", " big"], [np.nan, 5, 1, 9, 4, 5, 7, 2])
    edit = {"char edited": len("The city is "), "end edited": len("The city is London"),
            "char original": len("The capital is "), "end original": END_ORIGINAL}
    edited_curve, original_curve = window(edited, ORIGINAL, edit, "surprisal", before=3, after=3)
    assert sorted(edited_curve) == sorted(original_curve) == [-1, 0, 1, 2]       # " city" / " capital" differ
