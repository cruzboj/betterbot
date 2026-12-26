from src.tools.expressions import split_expressions, votes_of_pieces, votes_format


def test_split_cuts_at_punctuation_and_drops_one_word_pieces():
    text = "Then he left, saying, that it was late. At this point, the rain fell."
    assert [x for _, _, x in split_expressions(text)] == ["Then he left", "that it was late", "At this point", "the rain fell"]


def test_split_positions_point_at_the_expression_in_the_text():
    text = "  First part; second part here.\nThird one"
    for s, e, x in split_expressions(text):
        assert text[s:e] == x


def test_rated_pieces_keep_their_votes_others_count_writers_who_highlighted_half_or_more():
    text = "The sky was blue, a strange cold fire burned, and nothing else."
    pieces = split_expressions(text)
    votes = votes_of_pieces(text, pieces, {"The sky was blue": 2},
                            [(1, "a strange cold fire burned"), (2, "cold fire burned"), (3, "nothing")])
    assert votes == [2, 2, 0]        # writer 3 covered less than half of "and nothing else"


def test_votes_are_capped_at_the_number_of_writers():
    text = "a b c"
    pieces = split_expressions(text)
    assert votes_of_pieces(text, pieces, {}, [(w, "a b c") for w in range(5)], most=3) == [3]


def test_votes_format_lists_ones_for_the_writers_who_said_novel():
    assert votes_format(["x y", "z w"], [2, 0]) == {"x y": [1, 1, 0], "z w": [0, 0, 0]}
