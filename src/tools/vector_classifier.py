"""A supervised classifier on any text vectors (one row per text, one column per number), e.g. the summary vectors of
src/tools/vector.py.

    model   each column scaled over the training texts, then logistic regression (L2, strength C): P(creative) for a
            text, and its label (creative when P >= 0.5). scaler "standard" = (x - mean) / sd; "robust" = (x - median)
            / quartile spread (p75 - p25)

Leave-one-out: for each text the scaling and the model are fitted on the other texts only, and only then is the text
labelled, so the text never helps build what labels it.

Nested leave-one-out: when several candidates (vector sets x values of C) are tried, picking the one with the best
leave-one-out score and reporting that score is too optimistic. Nested leave-one-out picks the candidate for each
left-out text using only the other texts (their own leave-one-out), then labels the text with it: the score to
expect from "try these candidates, keep the best" on a new text.
"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler

SCALERS = {"standard": StandardScaler, "robust": RobustScaler}

# data: 1, 2, 3, 4, 100
# (StandardScaler): average = 22      ← pulled up by the 100
# (RobustScaler): middle  = 3       ← the 100 makes no difference
# StandardScaler()     # (value − average) ÷ spread

def train(vectors, kinds, C=1.0, scaler="standard"):
    """Fit the scaling and the logistic regression on these vectors (a DataFrame) and their kinds."""
    is_creative = (np.asarray(kinds) == "creative").astype(int) # 1 or 0
    model = make_pipeline(SCALERS[scaler](), LogisticRegression(C=C, max_iter=20_000)) #20,000 tries limit 
    model.fit(vectors.to_numpy(dtype=float), is_creative)
    return model


def probability_creative(model, vectors):
    """P(creative) for each row of `vectors` (an array, same order)."""
    return model.predict_proba(vectors.to_numpy(dtype=float))[:, 1]


def label_of(probability):
    return "creative" if probability >= 0.5 else "factual"


def log_odds(probabilities):
    """log(P / (1 - P)): how far a text is from where the label flips (0 = the flip, above = creative). It is the
    classifier's weighted sum itself; P squeezes it near 0 and 1, so equal steps in P are not equal distances."""
    probabilities = np.asarray(probabilities, dtype=float)
    return np.log(probabilities / (1 - probabilities))


def _loo_probabilities(vectors, kinds, C, scaler):
    """
        L-O-O: leave-one-out
        P(creative) of each row from a model trained on the other rows.
    """
    probabilities = []
    for left_out in range(len(vectors)):
        others = [row for row in range(len(vectors)) if row != left_out]
        model = train(vectors.iloc[others], [kinds[row] for row in others], C, scaler)
        probabilities.append(float(probability_creative(model, vectors.iloc[[left_out]])[0]))
    return np.array(probabilities)


def leave_one_out(vectors, kinds, C=1.0, scaler="standard"):
    """Label every text with a model trained on all the other texts. Returns a DataFrame, one row per text:
    text, kind, P(creative), label, right."""
    kinds = list(kinds)
    probabilities = _loo_probabilities(vectors, kinds, C, scaler)
    labels = [label_of(p) for p in probabilities]
    return pd.DataFrame({"text": list(vectors.index), "kind": kinds, "P(creative)": probabilities, "label": labels,
                         "right": [label == kind for label, kind in zip(labels, kinds)]})


def _nested_row(left_out, candidates, kinds, names, Cs, scaler):
    """One text of nested_leave_one_out: pick the best (candidate, C) on the other texts, then label this text."""
    others = [row for row in range(len(names)) if row != left_out]
    other_kinds = [kinds[row] for row in others]
    best, best_right = None, -1
    for name, vectors in candidates.items():
        for C in Cs:
            inner = _loo_probabilities(vectors.iloc[others], other_kinds, C, scaler)
            right = sum(label_of(p) == kind for p, kind in zip(inner, other_kinds))
            if right > best_right:
                best, best_right = (name, C), right
    name, C = best
    model = train(candidates[name].iloc[others], other_kinds, C, scaler)
    probability = float(probability_creative(model, candidates[name].iloc[[left_out]])[0])
    label = label_of(probability)
    return {"text": names[left_out], "kind": kinds[left_out], "chosen": f"{name}, C={C}",
            "P(creative)": probability, "label": label, "right": label == kinds[left_out]}


def nested_leave_one_out(candidates, kinds, Cs=(0.1, 0.3, 1.0, 3.0), scaler="standard", n_jobs=1):
    """candidates: {name: vectors DataFrame}, all with the same rows in the same order. For each left-out text, every
    (candidate, C) is scored by leave-one-out on the other texts; the best one (on a tie the first, in the order
    given, then the smaller C) is trained on the other texts and labels the left-out text.
    n_jobs: texts handled at the same time (-1 = one per CPU core); the result is the same.
    Returns a DataFrame, one row per text: text, kind, chosen, P(creative), label, right."""
    kinds = list(kinds)
    names = list(next(iter(candidates.values())).index)
    rows = Parallel(n_jobs=n_jobs)(delayed(_nested_row)(left_out, candidates, kinds, names, Cs, scaler)
                                   for left_out in range(len(names)))
    return pd.DataFrame(rows)


def weights(model, columns):
    """Each column's coefficient in the model (on scaled numbers), smallest first. Negative: a larger value pushes
    toward factual; positive: toward creative."""
    coefficients = model.named_steps["logisticregression"].coef_[0]
    return pd.Series(coefficients, index=list(columns)).sort_values()


def group_ratio(vectors, in_group, new_vectors):
    """How close each new text is to one group of texts (e.g. the fairy tales) compared with the other texts.
    Each column is scaled over `vectors`; a group's centre is the average of its texts. Returns, per new text,
    distance to the others' centre / (distance to the group's centre + distance to the others' centre):
    above 0.5 = nearer to the group. in_group: True/False per row of `vectors`."""
    in_group = np.asarray(in_group, dtype=bool)
    scaler = StandardScaler().fit(vectors.to_numpy(dtype=float))
    known = scaler.transform(vectors.to_numpy(dtype=float))
    new = scaler.transform(new_vectors.to_numpy(dtype=float))
    to_group = np.linalg.norm(new - known[in_group].mean(axis=0), axis=1)
    to_others = np.linalg.norm(new - known[~in_group].mean(axis=0), axis=1)
    return to_others / (to_group + to_others)


def group_ratio_leave_one_out(vectors, in_group):
    """group_ratio of every text of `vectors`, each from centres and a scaling made without it."""
    in_group = np.asarray(in_group, dtype=bool)
    ratios = []
    for left_out in range(len(vectors)):
        others = [row for row in range(len(vectors)) if row != left_out]
        ratios.append(group_ratio(vectors.iloc[others], in_group[others], vectors.iloc[[left_out]])[0])
    return np.array(ratios)
