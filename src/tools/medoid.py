"""The nearest-medoid classifier: label a text factual or creative by which kind's centre text it is closer to.

Words used here:
    distance table  a square table of distances between the human texts: table[i][j] = distance from text i to text j
    kinds           the real kind of each text in the table, in the same order: ["factual", "creative", ...]
    medoid          the centre text of a kind: the one text of that kind with the smallest total distance to the
                    other texts of that kind (always a real text, never an average)

How a text is labelled: find the factual medoid and the creative medoid, then give the text the kind of the medoid
it is closer to (on a tie: factual).
"""
import numpy as np

KINDS = ("factual", "creative")


def kind_medoids(table, kinds, leave_out=None):
    """Find the medoid of each kind. Returns {"factual": its row number, "creative": its row number}.
    leave_out: the row number of a text to ignore (it cannot become a medoid and does not count in the totals)."""
    table = np.asarray(table)
    medoids = {}
    for kind in KINDS:
        members = []                                  # the row numbers of this kind's texts
        for row_number, text_kind in enumerate(kinds):
            if text_kind == kind and row_number != leave_out:
                members.append(row_number)

        best_member, best_total = None, None
        for member in members:
            total = table[member, members].sum()                     # its distance to all texts of its kind
            if best_total is None or total < best_total:            # on a tie the first member is kept
                best_member, best_total = member, total
        medoids[kind] = best_member
    return medoids


def nearer_medoid(distances, medoids):
    """The label of one text. distances: the text's distance to every human text (one row of a distance table)."""
    to_factual = distances[medoids["factual"]]
    to_creative = distances[medoids["creative"]]
    if to_factual <= to_creative:
        return "factual"
    return "creative"


def medoid_leave_one_out(table, kinds):
    """The label of each human text, found without it: the medoids are found again from the other texts, so a text
    is never labelled by itself."""
    labels = []
    for row_number in range(len(kinds)):
        medoids = kind_medoids(table, kinds, leave_out=row_number)
        labels.append(nearer_medoid(table[row_number], medoids))
    return labels


def medoid_labels(new_vs_references, table, kinds):
    """The label of each new text, from the medoids of all the human texts.
    new_vs_references: one row per new text, its distance to every human text (same order as table and kinds)."""
    medoids = kind_medoids(table, kinds)
    labels = []
    for distances in new_vs_references:
        labels.append(nearer_medoid(distances, medoids))
    return labels
