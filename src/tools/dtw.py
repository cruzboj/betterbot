"""DTW distances between raw curves, and a saved copy of each table so it is computed only once.

    window      DTW may shift a curve by at most `window_share` of the references' median curve length
"""
import numpy as np
import pandas as pd
from tslearn.metrics import cdist_dtw
from tslearn.utils import to_time_series_dataset


def window_radius(curves, window_share):
    """How far (in points) DTW may shift a curve: window_share of the median curve length, at least 1."""
    return max(1, int(round(window_share * np.median([len(values) for values in curves]))))


def dtw_to_references(curves, reference_curves, window_share):
    """curves x references table of DTW distances between raw curves."""
    return cdist_dtw(to_time_series_dataset(curves), to_time_series_dataset(reference_curves),
                     global_constraint="sakoe_chiba",
                     sakoe_chiba_radius=window_radius(reference_curves, window_share))


def saved_dtw_table(path, curves, names, reference_curves=None, reference_names=None, window_share=None):
    """The names x reference_names DTW table: read from `path` if it was saved before (the curves are then not
    needed), else computed with dtw_to_references and saved there with its row and column names.
    Without reference_names (and reference_curves) the texts are compared with each other: a square table.
    shortcut: the file is found by its name only, so delete it after changing a signal or rereading a text."""
    if reference_names is None:
        reference_curves, reference_names = curves, names
    if path.exists():
        return pd.read_csv(path, index_col=0).loc[names, reference_names].to_numpy()
    if window_share is None:
        raise ValueError(f"{path} is not saved yet: pass window_share so it can be computed")
    table = dtw_to_references(curves, reference_curves, window_share)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(table, index=names, columns=reference_names).to_csv(path)
    return table
