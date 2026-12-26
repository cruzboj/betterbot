"""How creative a text is, from 0 (the factual medoid) to 1 (the creative medoid) (task 4 of the 2026-12-04 plan).
Works on any distance table to the human reference texts, e.g. the classifier's signal pair.

    ratio           distance to the factual medoid / (distance to factual + distance to creative): 0.5 = as far
                    from both; a text far from both medoids also lands near 0.5
    separation      the distance between the two medoids divided by how far a human text usually is from its own
                    kind's medoid (median): how far apart the kinds are, in a unit every signal shares
    surprisal score how unexpected the words are to the model, on the same 0-100 scale; needs no distance table
"""
import numpy as np


def creativity_ratio(to_factual, to_creative):
    return to_factual / (to_factual + to_creative)


def kind_separation(table, kinds, medoids):
    """medoids: {kind: index of its medoid in the table}."""
    table = np.asarray(table)
    to_own = [table[i][medoids[k]] for i, k in enumerate(kinds) if i != medoids[k]]
    return float(table[medoids["factual"]][medoids["creative"]] / np.median(to_own))


def text_score(row, medoids):
    """The ratio of one text from its row of distances to the references and the medoids' indexes."""
    return creativity_ratio(row[medoids["factual"]], row[medoids["creative"]])


def spread_pick(values, count):
    """Positions of `count` values spread evenly over the sorted values, the lowest and highest included."""
    order = np.argsort(values, kind="stable")
    return [int(order[i]) for i in np.linspace(0, len(values) - 1, count).round().astype(int)]


def write_blind_ranking(texts, folder, key_path, seed=7):
    """Copy each text ({text, path, ratio}) to folder/text_01.txt ... in a random order, save which is
    which (with the scores) to key_path, and add an empty your_ranking.csv unless one is already there."""
    import pandas as pd

    folder.mkdir(parents=True, exist_ok=True)
    key_rows = []
    for number, position in enumerate(np.random.default_rng(seed).permutation(len(texts)), start=1):
        text = texts[position]
        blind_name = f"text_{number:02d}"
        (folder / f"{blind_name}.txt").write_text(text["path"].read_text(encoding="utf-8"), encoding="utf-8")
        key_rows.append({"blind name": blind_name, "text": text["text"], "ratio": text["ratio"]})
    key_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(key_rows).to_csv(key_path, index=False)
    ranking = folder / "your_ranking.csv"
    if not ranking.exists():        # never overwrite a ranking already filled in
        pd.DataFrame({"blind name": [r["blind name"] for r in key_rows],
                      "your rank (1 = most factual)": ""}).to_csv(ranking, index=False)


def score_100(values, human_values, flip=0.5):
    """The creativity score on 0-100: 50 = as close to both medoids (where the classifier's label flips), and the
    human text farthest from 50 lands on 0 (if factual-side) or 100 (if creative-side). One straight scale, the same
    on both sides, so a change of 5 points means the same anywhere. New texts beyond the human ones go below 0 or
    above 100 (not clipped).
    flip: the value where the label flips: 0.5 for the ratio, 0 for vector_classifier.log_odds."""
    reach = max(abs(h - flip) for h in human_values)
    return [float(50 + 50 * (v - flip) / reach) for v in values]


def surprisal_score(surprisal, creative_surprisal, known_by_heart):
    """How unexpected each text's words are to the model, on 0-100: 50 = the middle creative text, and the creative
    text farthest from it lands on 0 or 100 (score_100).
    surprisal: each text's average surprisal. creative_surprisal: the same for the creative texts that set the scale.
    known_by_heart: creative texts below this average are left out of the scale, because the model seems to recite
    them; they still get a score when they are in `surprisal`, but it should not be used."""
    scale = [value for value in creative_surprisal if value >= known_by_heart]
    return score_100(surprisal, scale, flip=float(np.median(scale)))
