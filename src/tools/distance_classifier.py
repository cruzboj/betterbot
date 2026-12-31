"""A supervised classifier on DTW distance vectors: logistic regression learns how much each signal counts.

    distance vector   one text's numbers: for each signal, its DTW distance to that signal's factual medoid and to
                      its creative medoid, each divided by the signal's typical distance (2 numbers per signal)
    medoid            the text of a kind with the smallest total distance to the other texts of its kind, found per
                      signal from the training texts only
    typical distance  the median distance between two different training texts, per signal
    model             each number standardised (mean 0, sd 1 over the training texts), then logistic regression
                      (L2, strength C): P(creative) for a text, and its label (creative when P >= 0.5)

Leave-one-out: for each text the medoids, typical distances, standardisation and model are all fitted on the other
texts only, and only then is the text labelled, so the text never helps build what labels it.

Takes square DTW tables {signal: texts x texts array}, rows and columns in the same text order as `kinds`.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

KINDS = ("factual", "creative")


def medoid(table, rows):
    """The row in `rows` with the smallest total distance to the other rows in `rows` (the first on a tie)."""
    rows = list(rows)
    totals = np.asarray(table, dtype=float)[np.ix_(rows, rows)].sum(axis=1)
    return rows[int(np.argmin(totals))]


def typical_distance(table, rows):
    """The median distance between two different texts among `rows` (a text against itself is left out)."""
    rows = list(rows)
    block = np.asarray(table, dtype=float)[np.ix_(rows, rows)]
    not_diagonal = ~np.eye(len(rows), dtype=bool)
    return float(np.median(block[not_diagonal]))


def fit_centres(tables, kinds, rows):
    """Per signal, from the training rows only: {signal: {"factual": row, "creative": row, "typical": distance}}."""
    kinds = np.asarray(kinds)
    centres = {}
    for signal, table in tables.items():
        entry = {"typical": typical_distance(table, rows)}
        for kind in KINDS:
            members = [row for row in rows if kinds[row] == kind]
            entry[kind] = medoid(table, members)
        centres[signal] = entry
    return centres


def distance_vectors(tables, centres, rows):
    """The distance vectors of `rows`: a DataFrame with one row per text (index = row number) and the columns
    '<signal> to factual', '<signal> to creative'."""
    rows = list(rows)
    columns = {}
    for signal, table in tables.items():
        table = np.asarray(table, dtype=float)
        centre = centres[signal]
        for kind in KINDS:
            columns[f"{signal} to {kind}"] = table[rows, centre[kind]] / centre["typical"]
    return pd.DataFrame(columns, index=rows)


def train(tables, kinds, rows, C=1.0):
    """Fit the centres and the model on the training rows. Returns {"centres", "model", "features"}."""
    centres = fit_centres(tables, kinds, rows)
    vectors = distance_vectors(tables, centres, rows)
    is_creative = (np.asarray(kinds)[list(rows)] == "creative").astype(int)
    model = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=10_000))
    model.fit(vectors.to_numpy(), is_creative)
    return {"centres": centres, "model": model, "features": list(vectors.columns)}


def probability_creative(trained, tables, rows):
    """P(creative) for each of `rows`, from a trained classifier (an array, same order as rows)."""
    vectors = distance_vectors(tables, trained["centres"], rows)
    return trained["model"].predict_proba(vectors.to_numpy())[:, 1]


def label_of(probability):
    return "creative" if probability >= 0.5 else "factual"


def leave_one_out(tables, names, kinds, C=1.0):
    """Label every text with a classifier trained on all the other texts. Returns a DataFrame, one row per text:
    text, kind, P(creative), label, right."""
    results = []
    for left_out in range(len(names)):
        rows = [row for row in range(len(names)) if row != left_out]
        trained = train(tables, kinds, rows, C)
        probability = float(probability_creative(trained, tables, [left_out])[0])
        label = label_of(probability)
        results.append({"text": names[left_out], "kind": kinds[left_out], "P(creative)": probability,
                        "label": label, "right": label == kinds[left_out]})
    return pd.DataFrame(results)


def weights(trained):
    """Each distance's coefficient in the model (on standardised numbers), smallest first. Negative: a larger
    distance pushes toward factual; positive: toward creative."""
    coefficients = trained["model"].named_steps["logisticregression"].coef_[0]
    return pd.Series(coefficients, index=trained["features"]).sort_values()
