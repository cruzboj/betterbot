"""The after-effect of a wrong word ("curveball", task 2 of the 2026-12-04 plan): how the model reads the tokens
that follow an edit.

    after effect    edited text minus original text, token by token, for the tokens right after the edit (the two
                    texts are the same there, so the difference is what the edit did to the model)
    mirror effect   for a word with no original to compare to: each token after it minus the token as far before it
    matches         the comparison group: tokens of untouched texts whose surprisal is close to the wrong word's
"""
import numpy as np


def tokens_within(tokens, start_char, end_char):
    """The tokens that overlap the characters start_char..end_char (a token keeps its leading space)."""
    return tokens[(tokens["char_end"] > start_char) & (tokens["char_start"] < end_char)]


def after_effect(edited_tokens, original_tokens, end_edited, end_original, column, count=10):
    """[edited - original] for up to `count` tokens after the edit; it stops where the two texts differ again."""
    edited_after = edited_tokens[edited_tokens["char_start"] >= end_edited].head(count)
    original_after = original_tokens[original_tokens["char_start"] >= end_original].head(count)
    differences = []
    for (_i, edited), (_j, original) in zip(edited_after.iterrows(), original_after.iterrows()):
        if edited["token"] != original["token"]:
            break
        differences.append(float(edited[column] - original[column]))
    return differences


def mirror_effect(values, first, last=None, count=10):
    """[values[last + k] - values[first - k]] for k = 1..count: each token after the word minus the token as far
    before it (`first`..`last`: the word's tokens; one token if `last` is not given). It stops at the text's edge or
    an empty value."""
    last = first if last is None else last
    differences = []
    for k in range(1, count + 1):
        if first - k < 0 or last + k >= len(values) or np.isnan(values[first - k]) or np.isnan(values[last + k]):
            break
        differences.append(float(values[last + k] - values[first - k]))
    return differences


def surprisal_matches(tables, target, width=0.5):
    """[(text name, token row)] of every token whose surprisal is within `width` bits of `target`."""
    matches = []
    for name, tokens in tables.items():
        surprisal = tokens["surprisal"].to_numpy(dtype=float)
        for row in range(len(surprisal)):
            if abs(surprisal[row] - target) <= width:
                matches.append((name, row))
    return matches


def window(edited_tokens, original_tokens, edit, column, before=5, after=10):
    """({position: value} in the edited text, {position: value} in the original) around one edit: 0 = the edit
    itself (its most extreme token, the max), -1.. = the tokens before it, 1.. = the tokens after it. A position is
    kept only while the two texts have the same token there, so a neighbouring edit cuts the window short."""
    edited, original = {}, {}
    edited_before = edited_tokens[edited_tokens["char_end"] <= edit["char edited"]].tail(before).iloc[::-1]
    original_before = original_tokens[original_tokens["char_end"] <= edit["char original"]].tail(before).iloc[::-1]
    for k, ((_i, e), (_j, o)) in enumerate(zip(edited_before.iterrows(), original_before.iterrows()), start=1):
        if e["token"] != o["token"]:
            break
        edited[-k], original[-k] = float(e[column]), float(o[column])
    inside_edited = tokens_within(edited_tokens, edit["char edited"], edit["end edited"])
    inside_original = tokens_within(original_tokens, edit["char original"], edit["end original"])
    if not inside_edited.empty:
        edited[0] = float(inside_edited[column].max())
    if not inside_original.empty:
        original[0] = float(inside_original[column].max())
    edited_after = edited_tokens[edited_tokens["char_start"] >= edit["end edited"]].head(after)
    original_after = original_tokens[original_tokens["char_start"] >= edit["end original"]].head(after)
    for k, ((_i, e), (_j, o)) in enumerate(zip(edited_after.iterrows(), original_after.iterrows()), start=1):
        if e["token"] != o["token"]:
            break
        edited[k], original[k] = float(e[column]), float(o[column])
    return edited, original
