from src.tools.text_cleaning import clean_text


def test_curly_quotes_and_dashes_become_plain():
    assert clean_text("“Don’t,” she said—“go.”") == "\"Don't,\" she said - \"go.\""
    assert clean_text("1990–2000 and 5 − 3") == "1990-2000 and 5 - 3"
    assert clean_text("grand----father, but--no") == "grand - father, but - no"


def test_accents_are_dropped_and_digits_kept():
    assert clean_text("Köningsberg café, Gepidæ in 1772") == "Koningsberg cafe, Gepidae in 1772"


def test_words_in_other_alphabets_are_removed():
    assert clean_text("from Greek ἄνθραξ (anthrax), coal") == "from Greek (anthrax), coal"
    assert clean_text("the Great Wall (长城) is long") == "the Great Wall is long"


def test_symbols_and_markup_are_removed():
    assert clean_text("a *lot* of _people_ at 30°C") == "a lot of people at 30C"
    assert clean_text("end. * * * Next part") == "end. Next part"


def test_citations_are_removed_but_other_brackets_kept():
    assert clean_text("The Pharos[1] of Alexandria [12]") == "The Pharos of Alexandria"
    assert clean_text("HAMLET. [Aside.] Wormwood") == "HAMLET. [Aside.] Wormwood"


def test_gutenberg_footnotes_and_their_marks_are_removed():
    text = ("with oars, 13 and the distance. 12 11 (return) [ Mallet, c. iv. p. 55. ] Back in 1772 to the text. "
            "Gepidae. 18 The end. 181 13 (return) [ Tacit. Germania, c. 44.] 14 (return) [ cut off at the end")
    assert clean_text(text) == "with oars, and the distance. Back in 1772 to the text. Gepidae. The end."


def test_footnote_section_at_the_end_is_removed():
    assert clean_text("the hymn (*1) was sung.\n\nFootnotes—Four Beasts (*1) Flavius says") == "the hymn was sung."


def test_line_breaks_are_kept_and_spaces_squeezed():
    assert clean_text("Once upon\ta   midnight ,\n\n\nweak and weary ") == "Once upon a midnight,\n\nweak and weary"
