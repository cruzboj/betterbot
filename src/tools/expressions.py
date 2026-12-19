"""Break a text into expressions the way the writers' dataset did ("Death of the Novel(ty)"): cut at punctuation,
keep pieces of at least `min_words` words (2 gives 92% of the dataset's own pieces word for word). Give each expression its number of novel votes, and write the votes in the
{expression: [1, 1, 0]} form (1 = a writer said novel; the order of the writers means nothing).
"""
import re

CUT = r"[.,;:!?\u2014\u2013\"\u201c\u201d()\[\]\u2026\n]+"


def split_expressions(text, min_words=2):
    """[(start, end, expression)] in reading order; the expression is text[start:end] without outer spaces."""
    pieces = []
    for m in re.finditer(rf"[^{CUT[1:-2]}]+", text):
        s, e = m.start(), m.end()
        while s < e and text[s].isspace():
            s += 1
        while e > s and text[e - 1].isspace():
            e -= 1
        if len(text[s:e].split()) >= min_words:
            pieces.append((s, e, text[s:e]))
    return pieces


def votes_of_pieces(text, pieces, rated_votes, highlights, most=3):
    """Novel votes of each piece. A rated piece keeps its rating's votes ({expression: votes}). Any other piece gets one
    vote per writer who highlighted at least half of it ([(writer, highlighted text)]), at most `most`: the dataset
    counts a piece nobody highlighted as not novel for every writer."""
    spans = {}
    for writer, highlighted in highlights:
        s = text.find(highlighted)
        if s >= 0:
            spans.setdefault(writer, []).append((s, s + len(highlighted)))
    votes = []
    for s, e, expression in pieces:
        if expression in rated_votes:
            votes.append(int(rated_votes[expression]))
            continue
        writers = 0
        for writer_spans in spans.values():
            covered = sum(max(0, min(e, he) - max(s, hs)) for hs, he in writer_spans)
            writers += covered >= (e - s) / 2
        votes.append(min(most, writers))
    return votes


def votes_format(expressions, votes, raters=3):
    """{expression: [1] * votes + [0] * (raters - votes)}."""
    return {x: [1] * int(v) + [0] * (raters - int(v)) for x, v in zip(expressions, votes)}
