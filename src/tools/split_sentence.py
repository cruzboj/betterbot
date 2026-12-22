import re

def _check_special_symbols(target_symbols: str, next_word: str = "") -> bool:
    """Does the word `target_symbols` end a sentence? (`next_word` is the word after it.)"""
    cleaned_word = target_symbols.rstrip('"\')]}')
    if not cleaned_word:
        return False

    last_symbol = cleaned_word[-1]
    if last_symbol in ("!", "?"):
        return True

    if last_symbol == ".":
        stem = cleaned_word[:-1]
        if stem.lower() in ABBREVIATIONS:                       # "Mr." / "Dr." / "c." never end a sentence
            return False
        if re.fullmatch(r"(?:[A-Za-z]\.){2,}", cleaned_word):   # "U.S." / "e.g."
            return False
        if len(stem) <= 2 and stem.isalpha() and stem[0].isupper():
            if next_word and next_word[0].isupper():            # an initial: "J. Smith"
                return False
        return True

    return False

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