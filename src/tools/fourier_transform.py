"""Fourier transform of a curve: which waves (slow trends, fast word-to-word jitter) the curve is made of.

    fourier_transform   one curve -> a new curve: its amplitude spectrum
"""
import numpy as np


def fourier_transform(curve):
    """One curve in, one curve out: the amplitude of each wave speed k = 1 .. words/2, slow to fast.

    Takes:
        curve   a 1-D curve (one signal), e.g. curves_of(...)[i]           -> returns a 1-D curve
                or a (words x 2) curve (two signals), two_signal_curve(...) -> returns a (words/2 x 2) curve,
                each column transformed on its own

    The curve's average level is taken off first (it is a level, not a wave), then np.fft.rfft.
    The result can go anywhere a curve goes (plot it, DTW it, medoid_table(..., transform=fourier_transform)).
    """
    values = np.asarray(curve, dtype=float)
    n = len(values)
    centred = values - values.mean(axis=0)
    amplitude = 2 * np.abs(np.fft.rfft(centred, axis=0)[1:]) / n    # row 0 (k = 0) is the level: left out
    if n % 2 == 0:
        amplitude[-1] /= 2                                           # the fastest speed has no mirror term
    return amplitude
