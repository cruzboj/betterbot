import pytest

from src.tools.fetch_texts import (between, decode, excerpt, fetch, html_blocks, svg_lines, wiki_body,
                                   without_line_numbers, xkcd_lines)


def test_excerpt_starts_and_ends_on_full_sentences():
    text = "One two three. Four five six. Seven eight nine. Ten eleven twelve."
    assert excerpt(text, 0, 7) == "One two three. Four five six."
    assert excerpt(text, 0.3, 4) == "Seven eight nine."


def test_excerpt_keeps_a_short_text_whole():
    assert excerpt("No full stop here", 0, 700) == "No full stop here"


def test_html_blocks_leaves_out_headers_and_scripts():
    page = "<div class='ws-header'>Title<br><b>x</b></div><script>a()</script><p>Once <i>upon</i> a time.</p><h2>Next</h2>"
    assert html_blocks(page) == ["Once upon a time.", "Next"]
    assert html_blocks(page, only_paragraphs=True) == ["Once upon a time."]


def test_wiki_body_drops_headings_and_end_sections():
    assert wiki_body("Intro.\n\n== History ==\nOld.\n\n== See also ==\nMore.") == "Intro. Old."


def test_comic_text():
    assert svg_lines("<svg><text><tspan>Hello</tspan><tspan>you &amp; me</tspan></text></svg>") == ["Hello you & me"]
    assert xkcd_lines("[[A man sits.]]\nMan: Hi.\n{{Title text: joke}}") == "A man sits. Man: Hi."


def test_unknown_source():
    with pytest.raises(ValueError):
        fetch("fax", "x")


def test_decode_keeps_utf8_quotes_when_one_byte_is_broken():
    assert decode("couldn\u2019t, don\u2019t".encode("utf-8") + b" \xff") == "couldn\u2019t, don\u2019t "
    assert decode("couldn\u2019t".encode("cp1252")) == "couldn\u2019t"


def test_between_cuts_at_the_phrases():
    assert between("Title page. Once upon a time. Menu", "Once", "Menu") == "Once upon a time."
    assert between("All of it") == "All of it"
    with pytest.raises(ValueError):
        between("text", start="missing")


def test_without_line_numbers():
    assert without_line_numbers("body and in soul.90 XI. In 1820 she came") == "body and in soul. XI. In 1820 she came"
