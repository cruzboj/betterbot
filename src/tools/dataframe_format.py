"""Tables (and later figures) built on top of the tools, so the notebooks only call one function.

    medoid_table   how well the nearest-medoid classifier (leave one out) splits factual from creative,
                   one row per signal or signal pair
"""
import pandas as pd

from config.paths import DTW_TABLES_DIR
from config.qwen_config import DTW_WINDOW_SHARE
from src.tools.signals import curves_of
from src.tools.medoid import medoid_leave_one_out
from src.tools.pairs import pair_table, typical_distance
from src.tools.dtw import saved_dtw_table


def as_group(item):
    """One Signal -> (signal,). A pair (signal_a, signal_b) -> (signal_a, signal_b)."""
    if isinstance(item, (tuple, list)):
        return tuple(item)
    return (item,)


def transformed_dtw_table(signal, names, word_tables, token_tables, transform):
    """The texts x texts DTW table of one signal's curves after `transform` (e.g. fourier_transform).
    Saved in DTW_TABLES_DIR/<transform name>/<signal key>.csv the first time, read from there after that.
    shortcut: the file is found by its name only, so delete that folder after changing the transform."""
    path = DTW_TABLES_DIR / transform.__name__ / f"{signal.key}.csv"
    curves = None
    if not path.exists():
        curves = [transform(curve) for curve in curves_of(signal, names, word_tables, token_tables)]
    return saved_dtw_table(path, curves, names, window_share=DTW_WINDOW_SHARE)


def medoid_table(signals, names, kinds, save_to=None, transform=None, word_tables=None, token_tables=None):
    """Label every text with the nearest-medoid classifier (leave one out) per signal (or signal pair) and show how
    well that splits factual from creative.

    Takes:
        signals        a list; each item is one Signal                 e.g. [SIGNALS[0], SIGNALS[3]]
                       or a pair of Signals (a tuple of two)           e.g. [(SIGNALS[0], SIGNALS[3])]
                       (both may be mixed in one list)
        names, kinds   text names and their kind ("factual" / "creative"), same order (dataset_names, kinds_of)
        save_to        optional .csv path: the table is also saved there
        transform      optional function curve -> curve (e.g. fourier_transform): every text's curve goes through
                       it first, and DTW runs on the new curves. None = the saved DTW tables of the raw curves.
        word_tables, token_tables   from src.tools.signals.load_tables; needed only with a transform

    One signal  -> the DTW distance table of its curves.
    A pair      -> pairs.pair_table of the two signals' DTW tables.
    Then on that table: k-medoids for 2 groups, and the hierarchical tree cut in two.

    Returns a DataFrame, one row per item, best first:
        signal, name, correct, factual correct, creative correct, tree cut in two, centre texts, wrong cluster
    (counts are shown as "right/out of").
    """
    groups = [as_group(item) for item in signals]

    # every signal's saved DTW table, read once even if the signal is in several pairs
    single_tables = {}
    for group in groups:
        for signal in group:
            if transform is None:
                path = DTW_TABLES_DIR / "references" / f"{signal.key}.csv"
                single_tables[signal.key] = saved_dtw_table(path, None, names)
            else:
                single_tables[signal.key] = transformed_dtw_table(signal, names, word_tables, token_tables,transform)

    rows = []
    for group in groups:
        if len(group) == 1:
            table = single_tables[group[0].key]
        elif len(group) == 2:
            table_a = single_tables[group[0].key]
            table_b = single_tables[group[1].key]
            table = pair_table(table_a, table_b, typical_distance(table_a), typical_distance(table_b))
        else:
            raise ValueError(f"an item is one signal or a pair of two, got {len(group)} signals")

        labels = medoid_leave_one_out(table, kinds)
        # print(labels)
        # scores = score(names, kinds, labels)
        # tree_correct = score(names, kinds, tree_in_two(tree(table)))["correct"]

        rows.append({
            "signal": " + ".join(s.key for s in group),
            "name": " + ".join(s.name for s in group),
            "transform": "none" if transform is None else transform.__name__,
            "correct": sum(g == k for g, k in zip(labels, kinds)),
            "texts": len(names),
            "factual right": sum(g == k == "factual" for g, k in zip(labels, kinds)),
            "creative right": sum(g == k == "creative" for g, k in zip(labels, kinds)),
        })

    result = pd.DataFrame(rows).sort_values("correct", ascending=False).reset_index(drop=True)
    result["correct"] = result["correct"].astype(str) + "/" + result.pop("texts").astype(str)
    if save_to is not None:
        save_to.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(save_to, index=False)
    return result
