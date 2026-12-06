"""The nearest-medoid classifier, learnt only from the human reference texts.

    medoid          of a kind: the one real text of that kind whose total DTW distance to the other texts of that
                    kind is smallest (a real text, never an averaged curve)
    nearest medoid  a text gets the kind whose medoid is closer to it
    leave-one-out   how it is scored: each reference text is labelled by the medoids of the OTHER texts, so the
                    medoid is recomputed without it (a text may not be its own medoid)
"""
import numpy as np


def kind_medoids(table, kinds, leave_out=None):
    """{kind: index of its medoid} from a references x references distance table; `leave_out` is never used."""
    table = np.asarray(table)
    medoids = {}
    for kind_name in sorted(set(kinds)):
        members = [i for i, k in enumerate(kinds) if k == kind_name and i != leave_out]
        totals = table[np.ix_(members, members)].sum(axis=1)     # each member's distance to the rest of its kind
        medoids[kind_name] = members[int(np.argmin(totals))]     # argmin: on a tie, the first member
    return medoids


def nearer_medoid(row, medoids):
    """The kind whose medoid is closer in this row of distances to the references (a tie goes to factual)."""
    nearest, nearest_distance = None, None
    for kind_name in sorted(medoids, key=lambda k: k != "factual"):
        distance = row[medoids[kind_name]]
        if nearest_distance is None or distance < nearest_distance:
            nearest, nearest_distance = kind_name, distance
    return nearest


def medoid_leave_one_out(table, kinds):
    """The kind each reference text gets from the medoids of the other texts."""
    given = []
    for index in range(len(kinds)):
        given.append(nearer_medoid(np.asarray(table[index]), kind_medoids(table, kinds, leave_out=index)))
    return given



def medoid_labels(new_vs_references, table, kinds):
    """The kind each new text gets from the medoids of all the references (rows: new texts, columns: references)."""
    medoids = kind_medoids(table, kinds)
    labels = []
    for row in new_vs_references:
        labels.append(nearer_medoid(np.asarray(row), medoids))
    return labels
