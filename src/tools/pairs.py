"""Two signals at a time.

    typical distance    the median DTW distance between two different human texts, for one signal
    pair table          the two signals' DTW tables added, each first divided by its typical distance, so a distance
                        of 1 means "a normal difference between two texts" for both signals and neither dominates
    two-signal curve    for DTW on both signals at once: each word gets both values, each rescaled with its signal's
                        1st-99th percentile range over all human texts (the same two numbers for every text, so each
                        curve keeps its shape and level)
"""
import numpy as np


def typical_distance(table):
    """The median distance between two different texts of a square distance table (the diagonal, a text against
    itself, is left out)."""
    table = np.asarray(table, dtype=float)
    not_diagonal = ~np.eye(len(table), dtype=bool)
    distances_between_texts = table[not_diagonal]
    return float(np.median(distances_between_texts))


def pair_table(table_a, table_b, typical_a, typical_b):
    """The two distance tables added, each in units of its own typical distance."""
    scaled_a = np.asarray(table_a) / typical_a
    scaled_b = np.asarray(table_b) / typical_b
    return scaled_a + scaled_b


def percentile_range(curves, low=1, high=99):
    """(low percentile, high percentile) of all the values of all the curves together."""
    all_values = []
    for values in curves:
        all_values.extend(np.asarray(values, dtype=float))
    bottom = float(np.percentile(all_values, low))
    top = float(np.percentile(all_values, high))
    return bottom, top


def rescale(values, value_range):
    """Values moved so that value_range (bottom, top) becomes 0-1. Values outside the range go below 0 or above 1;
    nothing is clipped."""
    bottom, top = value_range
    return (values - bottom) / (top - bottom)


def two_signal_curve(word_table, column_a, column_b, range_a, range_b):
    """One text's two-signal curve: a (words x 2) array with signal a in the first column and signal b in the
    second, each rescaled with its range. Only the words where both signals have a value are kept, so each row
    holds the same word's two values."""
    a = word_table[column_a].to_numpy(dtype=float)
    b = word_table[column_b].to_numpy(dtype=float)
    both_measured = ~np.isnan(a) & ~np.isnan(b)

    a_rescaled = rescale(a[both_measured], range_a)
    b_rescaled = rescale(b[both_measured], range_b)
    return np.column_stack([a_rescaled, b_rescaled])
