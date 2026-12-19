import pandas as pd

from src.tools.genre import (GENRE_CUES, genre_cues, genre_table, pos_share_table, pos_shares, style_word_shares,
                             style_word_table, text_of)

STORY = "“Come here,” he said. She walked home and he followed her."
REPORT = "The cell divides every 20 minutes (see p. 3). Each cell contains a nucleus."


def test_text_of_joins_the_tokens_with_their_spaces():
    table = pd.DataFrame({"token": ["The", " cat", " sat", None, "."]})
    assert text_of(table) == "The cat sat."


def test_a_story_has_dialogue_past_tense_and_characters():
    cues = genre_cues(STORY)
    assert cues["quote_rate"] > 0
    assert cues["past_share"] > cues["present_share"]
    assert cues["third_person"] > 0
    assert cues["scholarly"] == 0


def test_a_report_has_present_tense_and_numbers():
    cues = genre_cues(REPORT)
    assert cues["quote_rate"] == 0
    assert cues["present_share"] > cues["past_share"]
    assert cues["third_person"] == 0
    assert cues["scholarly"] > 0


def test_genre_table_has_one_row_per_text():
    tables = {"a": pd.DataFrame({"token": [STORY]}), "b": pd.DataFrame({"token": [REPORT]})}
    table = genre_table(tables)
    assert list(table.index) == ["a", "b"]
    assert list(table.columns) == GENRE_CUES


def test_style_word_shares_counts_each_word_among_all_words():
    shares = style_word_shares("The cat and the dog. THE end!", ["the", "and", "of"])
    assert shares == {"the": 3 / 7, "and": 1 / 7, "of": 0.0}       # 7 words: the cat and the dog the end


def test_style_word_table_keeps_the_word_order():
    tables = {"a": pd.DataFrame({"token": ["the cat"]}), "b": pd.DataFrame({"token": ["of mice"]})}
    table = style_word_table(tables, ["of", "the"])
    assert list(table.columns) == ["of", "the"]
    assert table.loc["a", "the"] == 0.5 and table.loc["b", "of"] == 0.5


def test_pos_shares_add_up_to_one_over_all_tags():
    shares = pos_shares(STORY)
    assert abs(sum(shares.values()) - 1) < 0.2               # punctuation tags are not in the list
    assert shares["VBD"] > 0 and shares["PRP"] > 0


def test_pos_share_table_has_one_column_per_tag():
    table = pos_share_table({"a": pd.DataFrame({"token": [STORY]})}, tags=["VBD", "NN"])
    assert list(table.columns) == ["VBD", "NN"]
