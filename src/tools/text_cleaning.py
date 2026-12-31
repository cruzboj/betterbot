"""Clean a text before the model reads it: keep only the writing itself and ordinary punctuation.

Typography differs by source (curly quotes in novels, Greek words in encyclopedias), so without cleaning the
model's signals could tell the kinds apart by characters instead of by writing.

What clean_text does, in order:
    footnotes       Gutenberg footnotes "12 (return) [ ... ]" and the note numbers in the text that point to them,
                    "(*1)" marks, a "Footnotes" section at the end, and citations like "[1]"
    plain letters   curly quotes -> ' and ", dashes -> -, accents dropped (é -> e, æ -> ae)
    other alphabets a word with a letter outside a-z (Greek, Chinese) is removed
    symbols         anything that is not a letter, digit or ordinary punctuation is removed (*, _, °, £, ...)
    spacing         runs of spaces squeezed, no space before , . ; : ! ?, empty brackets removed; line breaks kept
"""
import re
import unicodedata

PLAIN = {"“": '"', "”": '"', "„": '"', "″": '"', "‘": "'", "’": "'", "′": "'", "–": "-", "−": "-",
         "—": " - ", "…": "...", "æ": "ae", "Æ": "Ae", "œ": "oe", "Œ": "Oe", "ß": "ss"}
KEPT = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 \n.,;:!?'\"-()[]/%&$")


def clean_text(text):
    text = _remove_footnotes(text)
    for odd, plain in PLAIN.items():
        text = text.replace(odd, plain)
    text = re.sub(r"-{2,}", " - ", text)                                   # Gutenberg "--" dashes
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))   # é -> e + accent mark -> e
    text = re.sub(r"\S*[^\x00-\x7F]\S*", lambda word: _symbols_only(word.group()), text)
    text = "".join(ch if ch in KEPT else (" " if ch == "\t" else "") for ch in text)
    text = re.sub(r"\(\s*\)|\[\s*\]", "", text)                           # brackets emptied above
    text = re.sub(r"[ ]{2,}", " ", text)
    text = re.sub(r" +([,.;:!?])", r"\1", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _symbols_only(word):
    """A word with a non-ASCII character: keep it if that character is only a symbol (30°C -> 30C), drop it if it
    is a letter of another alphabet, but keep the punctuation around it ("(长城)" -> "()")."""
    if any(unicodedata.category(ch).startswith("L") and ord(ch) > 127 for ch in word):
        return "".join(ch for ch in word if ch in "()[],.;:!?\"'")
    return word


def _remove_footnotes(text):
    text = re.sub(r"(?s)\n*\s*Footnotes?\s*[—:-].*$", "", text)             # a footnote section at the end
    text = re.sub(r"\(\*\d+\)", "", text)                                   # (*1) marks
    text = re.sub(r"\[\d+\]", "", text)                                     # [1] citations
    note_numbers = re.findall(r"(\d+)\s*\(return\)", text)
    text = re.sub(r"(?:\d+\s+)*\d+\s*\(return\)\s*\[[^\]]*(?:\]|$)", "", text)   # the notes, maybe cut off at the end
    for number in set(note_numbers):
        text = re.sub(rf"(?<=[^\d\s]) +{number}(?= )", "", text)           # "oars, 13 and" -> "oars, and"
    if note_numbers:                                                        # marks whose note was cut off the excerpt
        text = re.sub(r"(?<=[.,;:]) +\d{1,3}(?= )", "", text)
    return text
