"""The writers' novelty votes per expression ("Death of the Novel(ty)" dataset) and the measures we compare them with.

Votes: each rated expression has `votes` (writers who said novel), `raters` and `share` = votes / raters.
Percentiles: a signal's value of a word as a percentile inside its own story, so a long story is not favoured.
Peaks: an expression's value for a signal is its highest word (or token).
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, cohen_kappa_score, roc_auc_score


def expression_votes(ratings):
    """ratings: one row per (gen_passage_id, expression, annotator_id, novel) -> votes, raters, share per expression."""
    e = ratings.groupby(["gen_passage_id", "expression"]).agg(votes=("novel", "sum"), raters=("annotator_id", "nunique")).reset_index()
    e["share"] = e.votes / e.raters
    return e


def story_percentiles(values, low_is_novel=False):
    """Each value's percentile (0-1) inside its own story; NaN stays NaN."""
    values = pd.to_numeric(pd.Series(values), errors="coerce")
    return (-values if low_is_novel else values).rank(pct=True).to_numpy()










def expression_spans(text, expressions):
    """[(start, end)] of each expression's first place in the text; start = -1 when it is not there."""
    spans = []
    for expression in expressions:
        start = text.find(expression)
        if start < 0:
            start = text.find(expression.replace("\n", "\r\n"))
        spans.append((start, start + len(expression)))
    return spans




def words_inside(chars, start, end):
    """Row numbers of the measured words whose first character is inside text[start:end]."""
    chars = np.asarray(chars)
    return np.flatnonzero((chars >= start) & (chars < end))


def peak(values, rows, missing=np.nan):
    """The highest finite value among `rows`, or `missing` when there is none."""
    values = np.asarray(values, dtype=float)[rows]
    return np.nanmax(values) if np.isfinite(values).any() else missing


def detector_report(novel, value, passage, top=2):
    """How well one value per expression finds the novel ones: AUC, average precision, and the novel share among each
    story's `top` highest expressions."""
    picks = pd.DataFrame({"novel": novel, "v": value, "passage": passage}).sort_values("v", ascending=False).groupby("passage").head(top)
    return {"AUC": roc_auc_score(novel, value), "avg precision": average_precision_score(novel, value), f"top-{top} per story novel": picks.novel.mean()}




def one_writer_vs_others(ratings):
    """Every single judgment next to the share of the other writers who said novel on the same expression: how well
    the writers agree. -> DataFrame gen_passage_id, expression, label (0/1), others."""
    rows = []
    for (passage, expression), g in ratings.groupby(["gen_passage_id", "expression"]):
        for i, row in g.iterrows():
            others = g.drop(i).novel
            if len(others):
                rows.append((passage, expression, row.novel, others.mean()))
    return pd.DataFrame(rows, columns=["gen_passage_id", "expression", "label", "others"])


def novelty_measures(votes, score, label, rated):
    """The 0-3 model against the writers: rank agreement, AUC for "any writer" and "2+ writers" (also rated only),
    exact 0-3 hits and quadratic-weighted kappa."""
    votes, score, label, rated = map(np.asarray, (votes, score, label, rated))
    return {"Spearman": spearmanr(score, votes)[0], "AUC any": roc_auc_score(votes >= 1, score),
            "AUC 2+": roc_auc_score(votes >= 2, score),
            "AUC any, rated only": roc_auc_score(votes[rated] >= 1, score[rated]),
            "exact 0-3": np.mean(label == votes), "kappa": cohen_kappa_score(votes, label, weights="quadratic")}




def story_bootstrap_auc(novel, score, passage, resamples=2000, seed=0):
    """How sure an AUC is: draw the stories again with replacement (a story's expressions stay together), recompute.
    -> {"AUC", "low", "high"} with the 95% range, "resamples"."""
    t = pd.DataFrame({"novel": np.asarray(novel, bool), "score": np.asarray(score, float), "passage": np.asarray(passage)})
    stories = {p: g for p, g in t.groupby("passage")}
    names, rng, aucs = list(stories), np.random.default_rng(seed), []
    for _ in range(resamples):
        drawn = pd.concat([stories[p] for p in rng.choice(names, len(names))])
        if 0 < drawn.novel.mean() < 1:
            aucs.append(roc_auc_score(drawn.novel, drawn.score))
    low, high = np.percentile(aucs, [2.5, 97.5])
    return {"AUC": roc_auc_score(t.novel, t.score), "low": low, "high": high, "resamples": len(aucs)}


def expression_features(vectors, signals, layers, reading, layer, use_signals):
    """Model input: Qwen's vector at `layer` (reading 0 = mean of the expression's tokens, 1 = last token, None = no
    vector) followed by the signal columns when use_signals. vectors: (expressions, 2, layers, hidden)."""
    parts = [] if reading is None else [vectors[:, reading, list(layers).index(layer)]]
    if use_signals:
        parts.append(signals)
    return np.hstack(parts)
