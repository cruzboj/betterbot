"""Two signals at a time (task 1 of the 2026-12-04 plan).

    pair table          the two signals' DTW tables added, each first divided by its typical distance (the median
                        distance between two different human texts), so a distance of 1 means "a normal
                        difference between two texts" for both signals and neither dominates
    two-signal curve    for DTW on both signals at once: each word gets both values, each rescaled with its
                        signal's 1st-99th percentile range over all human texts (the same two numbers for every text,
                        so each curve keeps its shape and level)
"""
import numpy as np


def typical_distance(table):
    """The median DTW distance between two different texts of a references x references table."""
    table = np.asarray(table, dtype=float)
    return float(np.median(table[~np.eye(len(table), dtype=bool)]))


def pair_table(table_a, table_b, typical_a, typical_b):
    """The two tables added, each in units of its own typical distance."""
    return np.asarray(table_a) / typical_a + np.asarray(table_b) / typical_b



def percentile_range(curves, low=1, high=99):
    """(1st, 99th) percentile of all the values of all the curves pooled."""
    pooled = np.concatenate([np.asarray(c, dtype=float) for c in curves])
    return float(np.percentile(pooled, low)), float(np.percentile(pooled, high))


def two_signal_curve(word_table, column_a, column_b, range_a, range_b):
    """(words x 2) curve of the words where both columns have a value, each column rescaled so its signal's
    percentile range becomes 0-1 (values beyond the range go beyond 0-1; nothing is clipped)."""
    a = word_table[column_a].to_numpy(dtype=float)
    b = word_table[column_b].to_numpy(dtype=float)
    both = ~np.isnan(a) & ~np.isnan(b)
    return np.column_stack([(a[both] - range_a[0]) / (range_a[1] - range_a[0]),
                            (b[both] - range_b[0]) / (range_b[1] - range_b[0])])
