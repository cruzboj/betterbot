"""Text vectors: each text becomes one number per token metric, so texts can be compared, plotted and classified.

    token metric    one column of a token table (one row per token), e.g. surprisal or entropy
    prepared value  a token's value turned so that high = the model is unsure (flip), and squeezed with
                    log(1 + x) for the long-tailed metrics (log), so a few extreme tokens don't dominate the mean
    raw vector      the mean of each metric's prepared values over one text's tokens
    summary vector  several numbers per metric over one text's prepared values (see SUMMARIES): the mean, and the
                    lag-1 autocorrelation (whether unsure tokens come in runs or alone)
    verb share      the share of a text's measured words (nouns and verbs, from its word table) that are verbs
    scale           per metric, the median and the quartile spread (p75 - p25) of the reference texts' raw vectors;
                    fitted once on the references and applied unchanged to every text, new ones included
    vector          a raw vector in units of the scale: 0 = a typical reference text, +-1 = a normal difference

The order matters: flip and log are applied to each token, then the mean is taken, then the means are scaled.
Each text is never scaled on its own, or the level differences between factual and creative would disappear.
"""
from pathlib import Path

import numpy as np
import pandas as pd

TOKEN_METRICS = ["surprisal", "max_prob", "entropy", "self_certainty", "renyi", "fisher_rao"]

# how each metric is turned so that high = unsure (the others already are)
# A lambda is function in 1 line, e.g lambda x: 1 - x || f(x) = -x
FLIPS = {
    "max_prob": lambda values: 1 - values,          # 1 = sure of the top choice  -> 0
    "renyi": lambda values: -values,                # high = far from "no idea"   -> low
    "fisher_rao": lambda values: -values,           # 1 = sure                    -> -1
}

# long-tailed metrics: log(1 + x) before the mean
LOGGED = ["surprisal", "entropy"]


def text_names(tokens_dir, excluded=()):
    """The names of the token tables in tokens_dir (file names without .csv), sorted, without `excluded`."""
    names = []
    for path in sorted(Path(tokens_dir).glob("*.csv")):
        if path.stem not in excluded:
            names.append(path.stem)
    return names


def kinds_of(names):
    """'factual' or 'creative' for each name, from its file-name prefix."""
    kinds = []
    for name in names:
        if name.startswith("factual"):
            kinds.append("factual")
        elif name.startswith("creative"):
            kinds.append("creative")
        else:
            raise ValueError(f"{name}: the name starts with neither 'factual' nor 'creative'")
    return kinds


def read_tables(tokens_dir, names):
    """{name: token table} read from tokens_dir/<name>.csv."""
    tables = {}
    for name in names:
        tables[name] = pd.read_csv(Path(tokens_dir) / f"{name}.csv")
    return tables


def prepared_values(values, metric, flip=True, log=True):
    """One metric's token values with the missing ones dropped, then flipped and logged as set above."""
    values = np.asarray(values, dtype=float)    #convert to numpy array
    values = values[~np.isnan(values)]          #remove NaN values,
    if flip and metric in FLIPS:
        values = FLIPS[metric](values)
    if log and metric in LOGGED:
        values = np.log1p(np.clip(values, 0, None))    # these metrics are >= 0; clip guards rounding below 0
    return values


def raw_vector(table, metrics=TOKEN_METRICS, flip=True, log=True):
    """One text's raw vector: the mean of each metric's prepared values (a Series indexed by metric)."""
    means = {}
    for metric in metrics:
        means[metric] = prepared_values(table[metric], metric, flip, log).mean()
    return pd.Series(means)


def raw_vectors(tables, metrics=TOKEN_METRICS, flip=True, log=True):
    """Every text's raw vector: a DataFrame with one row per text (index = name) and one column per metric."""
    rows = {}
    for name, table in tables.items():
        rows[name] = raw_vector(table, metrics, flip, log)
    return pd.DataFrame(rows).T


def lag1_autocorrelation(values):
    """How much each token's value follows the one before it: near 1 = high and low values come in long runs,
    near 0 = no pattern, near -1 = it zigzags. 0 when there are too few values or they never change."""
    values = np.asarray(values, dtype=float)
    if len(values) < 3 or values[:-1].std() == 0 or values[1:].std() == 0:
        return 0.0
    return float(np.corrcoef(values[:-1], values[1:])[0, 1])


# numbers that summarise one metric's prepared values over a text (the column name ends with the key)
SUMMARIES = {
    "mean": lambda values: float(np.mean(values)),
    "lag1": lag1_autocorrelation,
}


def summary_vectors(tables, metrics=TOKEN_METRICS, summaries=("mean", "lag1"), flip=True, log=True):
    """Every text's summary numbers: a DataFrame with one row per text (index = name) and one column per metric and
    summary, named '<metric> <summary>' (e.g. 'surprisal mean', 'surprisal lag1'). Each summary is taken over the
    metric's prepared (flipped and logged) token values in reading order."""
    rows = {}
    for name, table in tables.items():
        row = {}
        for metric in metrics:
            values = prepared_values(table[metric], metric, flip, log) #table[metric] is one column
            for summary in summaries:
                row[f"{metric} {summary}"] = SUMMARIES[summary](values)
        rows[name] = row
    return pd.DataFrame(rows).T


def verb_share(word_table):
    """
    The share of a text's measured words (the word table's rows) that are verbs: stories narrate actions, so
    creative texts tend to have more verbs among their nouns and verbs.
    """
    return float((word_table["pos"] == "v").mean())


def verb_shares(word_tables):
    """
    takes word tables, looks at the column "pos" , counts how many "V" there are and return new column with mean of "V" for each word table
    """
    return pd.Series({name: verb_share(table) for name, table in word_tables.items()}, name="verb_share")


def fit_scale(reference_vectors):
    """Per metric, the median and the quartile spread of the reference texts' raw vectors.
    Returns a DataFrame with rows 'median' and 'spread' and one column per metric."""
    median = reference_vectors.median()
    spread = reference_vectors.quantile(0.75) - reference_vectors.quantile(0.25)
    return pd.DataFrame({"median": median, "spread": spread}).T


def scaled(raw, scale):
    """Raw vectors (one row per text) in units of a fitted scale: (raw - median) / spread."""
    return (raw - scale.loc["median"]) / scale.loc["spread"]
