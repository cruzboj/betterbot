"""Genre cues of a text: plain counts on its words that tend to differ between stories and expository writing.
They are not model signals: they describe how a text is written, and are used to explain why some texts are hard.

    quote_rate      quotation marks per word (dialogue: stories)
    past_share      share of the verbs in the past tense (narration: stories)
    present_share   share of the verbs in the present tense (general statements: expository writing)
    first_person    I / me / my / we / us / our per word
    third_person    he / she / him / her / his / hers per word (characters: stories)
    scholarly       share of words with a digit or a bracket (dates, citations, footnotes: expository writing)

Two wider tables for a classifier:
    style_word_table   how often each of a given list of words is used (e.g. NLTK's English stop words: "the", "of",
                       "had", "she", "is" ...); the share of each among the text's words
    pos_share_table    the share of each part-of-speech tag (Penn tags) among the text's tokens

The text is rebuilt from a token table by joining its tokens (they keep their spaces). Words are NLTK's word_tokenize
pieces made only of letters, lower case. Tags and tenses come from NLTK's part-of-speech tagger (VBD = past;
VBZ, VBP = present).
"""
import re
from collections import Counter

import nltk
import pandas as pd

# GENRE_CUES = ["quote_rate", "past_share", "present_share", "first_person", "third_person", "scholarly"]
# FIRST_PERSON = {"i", "me", "my", "mine", "we", "us", "our", "ours"}
# THIRD_PERSON = {"he", "she", "him", "her", "his", "hers"}
# QUOTES = ("\u201c", "\u201d", '"')
# PENN_TAGS = ["CC", "CD", "DT", "EX", "IN", "JJ", "JJR", "JJS", "MD", "NN", "NNS", "NNP", "NNPS", "PDT", "POS", "PRP",
#              "PRP$", "RB", "RBR", "RBS", "RP", "TO", "UH", "VB", "VBD", "VBG", "VBN", "VBP", "VBZ", "WDT", "WP", "WRB"]


def text_of(token_table):
    """The text of a token table: its tokens joined in order."""
    return "".join(token_table["token"].fillna("").astype(str))

def _words(text):
    """The text's words: word_tokenize pieces made only of letters, lower case."""
    return [word.lower() for word in nltk.word_tokenize(text) if word.isalpha()]


def style_word_shares(text, words):
    """{word: its count in the text / the text's number of words} for each word of `words`."""
    text_words = _words(text)
    counts = Counter(text_words)
    total = max(len(text_words), 1)
    return {word: counts[word] / total for word in words}


def style_word_table(token_tables, words):
    """style_word_shares of every text: one row per name, one column per word (in the order of `words`)."""
    words = list(words)
    return pd.DataFrame({name: style_word_shares(text_of(table), words)
                         for name, table in token_tables.items()}).T[words]

#delete

# def genre_cues(text):
#     """The genre cues of one text, as a dict (see GENRE_CUES)."""
#     words = nltk.word_tokenize(text)
#     tags = [tag for _, tag in nltk.pos_tag(words)]
#     letters_only = [word.lower() for word in words if word.isalpha()]
#     word_count = max(len(letters_only), 1)
#     verbs = [tag for tag in tags if tag.startswith("VB")]
#     verb_count = max(len(verbs), 1)
#     pieces = text.split()
#     return {
#         "quote_rate": sum(text.count(quote) for quote in QUOTES) / word_count,
#         "past_share": sum(tag == "VBD" for tag in verbs) / verb_count,
#         "present_share": sum(tag in ("VBZ", "VBP") for tag in verbs) / verb_count,
#         "first_person": sum(word in FIRST_PERSON for word in letters_only) / word_count,
#         "third_person": sum(word in THIRD_PERSON for word in letters_only) / word_count,
#         "scholarly": sum(bool(re.search(r"[\d\[\]()]", piece)) for piece in pieces) / max(len(pieces), 1),
#     }

# #delete
# def genre_table(token_tables):
#     """The genre cues of every text: a DataFrame with one row per name and one column per cue."""
#     return pd.DataFrame({name: genre_cues(text_of(table)) for name, table in token_tables.items()}).T[GENRE_CUES]



# #delete
# def pos_shares(text, tags=PENN_TAGS):
#     """{tag: its count among the text's tokens / the number of tokens} for each tag of `tags`."""
#     text_tags = [tag for _, tag in nltk.pos_tag(nltk.word_tokenize(text))]
#     counts = Counter(text_tags)
#     total = max(len(text_tags), 1)
#     return {tag: counts[tag] / total for tag in tags}

# #delete
# def pos_share_table(token_tables, tags=PENN_TAGS):
#     """pos_shares of every text: one row per name, one column per tag."""
#     tags = list(tags)
#     return pd.DataFrame({name: pos_shares(text_of(table), tags) for name, table in token_tables.items()}).T[tags]
