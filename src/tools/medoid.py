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


# ------------------------------------------------------------------------------------------
# choosing the signal (or pair) and testing it without peeking
# ------------------------------------------------------------------------------------------
def nested_leave_one_out(tables, kinds):
    """An honest score for "pick the best candidate, then use it". For each text, the candidate (a distance table)
    with the most right leave-one-out labels on the OTHER texts is chosen (the first in name order on a tie), and
    only then is the text labelled with it, so a text never helps choose the candidate that labels it.
    tables: {candidate name: square distance table, rows and columns in the order of kinds}.
    Returns (labels, the chosen candidate's name for each text)."""
    names = sorted(tables)
    right_without = {}          # name -> for each text i: how many of the other texts are labelled right without i
    for name in names:
        right = _right_without_two(tables[name], kinds)
        np.fill_diagonal(right, False)                  # a text is not counted in its own fold
        right_without[name] = right.sum(axis=1)

    labels = []
    chosen = []
    for row_number in range(len(kinds)):
        best_name = None
        for name in names:
            if best_name is None or right_without[name][row_number] > right_without[best_name][row_number]:
                best_name = name
        medoids = kind_medoids(tables[best_name], kinds, leave_out=row_number)
        labels.append(nearer_medoid(np.asarray(tables[best_name])[row_number], medoids))
        chosen.append(best_name)
    return labels, chosen


def _right_without_two(table, kinds):
    """right[i][j]: is text j labelled right when the medoids are found without texts i and j? Row i is
    medoid_leave_one_out on the table without text i, for every i at once (a loop over all of them would take hours
    over a thousand candidates). The diagonal (i == j) has no meaning."""
    table = np.asarray(table, dtype=float)
    kinds = np.asarray(kinds)
    count = len(kinds)
    medoid_without = {}         # kind -> [i, j]: the row of the kind's medoid when texts i and j are left out
    for kind in KINDS:
        members = np.flatnonzero(kinds == kind)
        total = table[np.ix_(members, members)].sum(axis=1)     # each member's distance to its whole kind

        # leaving a text out takes its distance out of every member's total, but only if it is of this kind
        is_member = kinds == kind
        removed = table[members] * is_member[None, :]            # [member, text]
        totals = total[:, None, None] - removed[:, :, None] - removed[:, None, :]      # [member, i, j]

        for position, member in enumerate(members):              # a left-out text cannot be the medoid
            totals[position, member, :] = np.inf
            totals[position, :, member] = np.inf
        medoid_without[kind] = members[np.argmin(totals, axis=0)]   # on a tie the first member, as kind_medoids

    texts = np.arange(count)[None, :]                             # j, along the columns
    to_factual = table[texts, medoid_without["factual"]]          # [i, j]: distance from text j to that medoid
    to_creative = table[texts, medoid_without["creative"]]
    labels = np.where(to_factual <= to_creative, "factual", "creative")
    return labels == kinds[None, :]


# ------------------------------------------------------------------------------------------
# several medoids per kind
# ------------------------------------------------------------------------------------------
def kind_group_medoids(table, kinds, groups, leave_out=None):
    """Each kind's texts split into `groups` groups of similar texts (k-medoids), and each group's medoid.
    Returns {"factual": [row numbers], "creative": [row numbers]}. groups=1 gives the plain kind medoid.
    leave_out: the row number of a text to ignore, as in kind_medoids."""
    table = np.asarray(table)
    medoids = {}
    for kind in KINDS:
        members = []
        for row_number, text_kind in enumerate(kinds):
            if text_kind == kind and row_number != leave_out:
                members.append(row_number)
        medoids[kind] = _group_medoids(table, members, groups)
    return medoids


def _most_central(table, rows):
    """The row with the smallest total distance to the other rows (on a tie the first one)."""
    best_row, best_total = None, None
    for row in rows:
        total = table[row, rows].sum()
        if best_total is None or total < best_total:
            best_row, best_total = row, total
    return best_row


def _group_medoids(table, members, groups):
    """`groups` medoids of the members. Start: the members' medoid, then the member farthest from the medoids chosen
    so far, until there are enough. Then repeat until nothing changes: give each member to its nearest medoid, and
    move each medoid to the most central member of its group."""
    chosen = [_most_central(table, members)]
    while len(chosen) < min(groups, len(members)):
        farthest, farthest_distance = None, -1.0
        for member in members:
            distance = min(table[member, medoid] for medoid in chosen)
            if distance > farthest_distance:
                farthest, farthest_distance = member, distance
        chosen.append(farthest)

    for _round in range(100):
        group_of = {}
        for medoid in chosen:
            group_of[medoid] = []
        for member in members:
            nearest = min(chosen, key=lambda medoid: table[member, medoid])      # on a tie the first medoid
            group_of[nearest].append(member)
        moved = []
        for group in group_of.values():
            if group:
                moved.append(_most_central(table, group))
        if moved == chosen:
            break
        chosen = moved
    return chosen


def nearest_group_medoid(distances, group_medoids):
    """The label of one text: the kind of the nearest group medoid (on a tie: factual)."""
    to_factual = min(distances[medoid] for medoid in group_medoids["factual"])
    to_creative = min(distances[medoid] for medoid in group_medoids["creative"])
    if to_factual <= to_creative:
        return "factual"
    return "creative"


def group_medoid_leave_one_out(table, kinds, groups):
    """Like medoid_leave_one_out, with `groups` medoids per kind: each text is labelled by the group medoids found
    without it."""
    table = np.asarray(table)
    labels = []
    for row_number in range(len(kinds)):
        medoids = kind_group_medoids(table, kinds, groups, leave_out=row_number)
        labels.append(nearest_group_medoid(table[row_number], medoids))
    return labels


def group_medoid_labels(new_vs_references, table, kinds, groups):
    """Like medoid_labels, with `groups` medoids per kind found from all the human texts."""
    medoids = kind_group_medoids(table, kinds, groups)
    labels = []
    for distances in new_vs_references:
        labels.append(nearest_group_medoid(distances, medoids))
    return labels
