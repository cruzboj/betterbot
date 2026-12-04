"""Fourier transform of a curve: which waves (slow trends, fast word-to-word jitter) the curve is made of.

This is the DISCRETE Fourier transform (DFT): a curve is a list of N samples (one per measured word), and the DFT
writes it as a sum of N/2 waves whose speeds are k = 1 .. N/2 waves over the whole curve.
np.fft.rfft is the fast algorithm (FFT) for the DFT of a real curve: same numbers, N log N instead of N^2 work.
`dft` below is the textbook O(N^2) formula, kept so the two can be checked against each other (method="dft").

    fourier_transform  the spectrum of one curve: for every wave speed k (k waves over the whole curve) its
                       frequency, amplitude, power and phase, and its period (curve length / k)
    dft                the DFT computed straight from its formula, X[k] = sum_n x[n] e^(-2 pi i k n / N)
    top_waves          the strongest waves of a spectrum, as a table
    fast_share         share of the power in the faster half of the speeds (1 = all jitter, 0 = all slow trend)
    smooth             the curve rebuilt from its slowest waves only (a low-pass filter): its trend
    band_powers        mean power density in equal frequency bands: a fixed-length fingerprint of a spectrum,
                       comparable across curves of any length (used to cluster texts by their spectra)
    spectrum_table     one row per text: strongest wave, fast share, total power
    write_csv          table.to_csv, retried briefly when Windows has the file locked (Docker bind mount)
    save_fourier       one measurement's curves -> its Fourier CSVs (spectra, summary, bands) in one folder
    waveform           test signals: sine, square, triangle, sawtooth, pulse, chirp, ... at a chosen frequency
    plot_fourier       one curve: the curve with its smoothed trend, and its spectrum with the top waves marked
    plot_spectra       several curves' spectra on one graph, on a frequency axis so any lengths line up

Frequency
    sample_rate  samples per unit of x. Default DEFAULT_SAMPLE_RATE = 1 sample per measured word, so frequency is
                 in cycles per word (0 .. 0.5). Give e.g. sample_rate=100 to read a signal as sampled at 100 Hz:
                 the frequency column is then in Hz (0 .. 50) and period in seconds.
    frequency    (waveform) how fast the test wave goes up and down, in cycles per x unit. Default
                 DEFAULT_FREQUENCY = 1/32: one cycle every 32 samples, 8 cycles over DEFAULT_POINTS = 256 samples.
    freq_range   (fourier_transform) (low, high): keep only the waves with frequency in that range.

A curve can be given as a list / numpy array, as {'block1': [...], 'block2': [...]} (blocks_cosine_result), or as
(word_table, column) from the saved CSVs. None / NaN values are skipped, as in the clustering.
The curve's average level is left out of the spectrum (the k = 0 term): it is the level, not a wave.

    from src.tools.fourier_transform import *
    plot_fourier(blocks_cosine_result, title="computer science")
    plot_fourier(waveform("square", frequency=0.05), title="square wave")
    plot_spectra({name: signal_curve(load_word_table(name)) for name in names})
"""
import re
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

KIND_COLORS = {"factual": "#2a78d6", "creative": "#eb6834"}     # same colours as the Qwen7B figures
STRETCH_LENGTH = 256                                              # same as Qwen7B/analysis/fourier.py

DEFAULT_SAMPLE_RATE = 1.0        # samples per x unit: 1 sample per measured word -> frequency in cycles per word
DEFAULT_FREQUENCY = 1 / 32       # waveform frequency (cycles per x unit): one cycle every 32 samples
DEFAULT_POINTS = 256             # waveform length in samples (8 whole cycles at the default frequency)
DEFAULT_BANDS = 32               # band_powers: number of equal frequency bands from 0 to the Nyquist frequency

WAVEFORMS = ["sine", "square", "triangle", "sawtooth", "reverse sawtooth", "pulse", "chirp", "damped sine",
             "am", "sum of sines", "white noise"]


# ------------------------------------------------------------------------------------------
# input
# ------------------------------------------------------------------------------------------
def as_curve(curve, column="mean_cos"):
    """Any curve format -> 1-D float array in reading order, None / NaN skipped.
    Accepts a list / array, a {'block1': [...], ...} dict, a DataFrame (its `column`), or (DataFrame, column)."""
    if isinstance(curve, tuple) and len(curve) == 2 and isinstance(curve[0], pd.DataFrame):
        curve, column = curve
    if isinstance(curve, pd.DataFrame):
        values = pd.to_numeric(curve[column], errors="coerce").to_numpy(dtype=float)
    elif isinstance(curve, dict):
        values = np.array([np.nan if v is None else float(v) for block in curve.values() for v in block], dtype=float)
    else:
        values = np.array([np.nan if v is None else float(v) for v in curve], dtype=float)
    return values[~np.isnan(values)]


def stretch(curve, length=STRETCH_LENGTH):
    """The curve resampled to `length` evenly spaced points (straight lines between neighbours), so curves of
    different lengths have spectra of the same speeds."""
    curve = as_curve(curve)
    return np.interp(np.linspace(0, len(curve) - 1, length), np.arange(len(curve)), curve)


# ------------------------------------------------------------------------------------------
# test signals
# ------------------------------------------------------------------------------------------
def waveform(kind="sine", frequency=None, points=DEFAULT_POINTS, sample_rate=None, amplitude=1.0, phase=0.0,
             duty=0.25, noise=0.0, seed=0):
    """A test signal of `points` samples, taken `sample_rate` times per x unit (default 1: x = sample index).
        frequency   cycles per x unit; None -> DEFAULT_FREQUENCY (keep it below sample_rate / 2, the Nyquist limit,
                    or the wave folds back onto a slower one: aliasing)
        amplitude   peak height;  phase  start of the cycle (radians);  duty  pulse: share of each cycle that is high
        noise       standard deviation of white noise added on top (0 = clean)
    kinds: see WAVEFORMS
        sine / square / triangle / sawtooth / reverse sawtooth / pulse   the classic periodic waves
        chirp         a sine whose frequency rises linearly from 0 to 2 x frequency over the signal
        damped sine   a sine that dies away exponentially (to about 5% at the end)
        am            amplitude modulation: a carrier at frequency, its height swinging at frequency / 8
        sum of sines  frequency + 3 x frequency (1/3 height) + 5 x frequency (1/5 height): the first terms of a square
        white noise   random values, every frequency equally strong (frequency is ignored)"""
    frequency = DEFAULT_FREQUENCY if frequency is None else float(frequency)
    sample_rate = DEFAULT_SAMPLE_RATE if sample_rate is None else float(sample_rate)
    if frequency >= sample_rate / 2 and kind != "white noise":
        print(f"warning: frequency {frequency} is at or above the Nyquist limit {sample_rate / 2}: it will alias")
    t = np.arange(points) / sample_rate
    cycle = (frequency * t + phase / (2 * np.pi)) % 1.0           # 0 .. 1 position inside the current cycle
    angle = 2 * np.pi * frequency * t + phase
    rng = np.random.default_rng(seed)

    if kind == "sine":
        values = np.sin(angle)
    elif kind == "square":
        values = np.where(cycle < 0.5, 1.0, -1.0)
    elif kind == "triangle":
        values = 1 - 4 * np.abs(cycle - 0.5)                        # -1 at the cycle start, +1 in the middle
    elif kind == "sawtooth":
        values = 2 * cycle - 1                                      # ramps up, drops
    elif kind == "reverse sawtooth":
        values = 1 - 2 * cycle                                      # drops, ramps down
    elif kind == "pulse":
        values = np.where(cycle < duty, 1.0, 0.0)                   # rectangular wave, high `duty` of the time
    elif kind == "chirp":
        duration = points / sample_rate
        values = np.sin(2 * np.pi * (frequency * t ** 2 / duration) + phase)   # instantaneous freq 0 -> 2 x frequency
    elif kind == "damped sine":
        duration = points / sample_rate
        values = np.exp(-3 * t / duration) * np.sin(angle)
    elif kind == "am":
        values = (1 + 0.6 * np.sin(2 * np.pi * frequency / 8 * t)) * np.sin(angle) / 1.6
    elif kind == "sum of sines":
        values = (np.sin(angle) + np.sin(3 * angle) / 3 + np.sin(5 * angle) / 5)
    elif kind == "white noise":
        values = rng.standard_normal(points)
    else:
        raise ValueError(f"unknown waveform {kind!r}; choose one of {WAVEFORMS}")
    values = amplitude * values
    if noise:
        values = values + rng.normal(0, noise, points)
    return values


# ------------------------------------------------------------------------------------------
# the transform
# ------------------------------------------------------------------------------------------
def dft(values):
    """The discrete Fourier transform straight from its formula, for the non-negative speeds k = 0 .. N/2:
        X[k] = sum over n of x[n] * exp(-2 pi i k n / N)
    O(N^2). Gives the same numbers as np.fft.rfft (the fast algorithm), which fourier_transform uses by default."""
    values = np.asarray(values, dtype=float)
    n = len(values)
    k = np.arange(n // 2 + 1)[:, None]
    positions = np.arange(n)[None, :]
    return (values[None, :] * np.exp(-2j * np.pi * k * positions / n)).sum(axis=1)


def fourier_transform(curve, length=None, column="mean_cos", sample_rate=None, freq_range=None, method="fft"):
    """The spectrum of one curve, as a table with one row per wave speed (k = 1 .. n/2):
        waves         k: how many times the wave goes up and down over the whole curve
        per_word      waves per measured word (k / curve length, 0 .. 0.5): the same speed means the same
                      thing in curves of any length
        frequency     per_word x sample_rate: cycles per x unit (default sample_rate 1 -> same as per_word;
                      sample_rate=100 -> Hz for a signal sampled at 100 Hz)
        period_words  how many measured words (samples) one up-and-down takes (original curve length / k)
        period        1 / frequency, in x units (seconds when sample_rate is in Hz)
        amplitude     how high the wave is, in the curve's own units (half its peak-to-peak height)
        power         amplitude squared: how much of the curve's swinging this wave holds
        phase         where the wave starts (radians)
    length=None uses the curve as it is; length=256 stretches it first (to compare curves of different lengths).
    sample_rate=None uses DEFAULT_SAMPLE_RATE (1 sample per word).
    freq_range=(low, high) keeps only the waves whose frequency is in [low, high] (None on a side = no limit).
    method="fft" (np.fft.rfft, fast) or "dft" (the formula, slow): both are the discrete Fourier transform."""
    sample_rate = DEFAULT_SAMPLE_RATE if sample_rate is None else float(sample_rate)
    values = as_curve(curve, column)
    if len(values) < 4:
        raise ValueError(f"a curve needs at least 4 points for a spectrum, this one has {len(values)}")
    original_length = len(values)
    if length is not None:
        values = stretch(values, length)
    n = len(values)
    centred = values - values.mean()
    if method == "fft":
        coefficients = np.fft.rfft(centred)
    elif method == "dft":
        coefficients = dft(centred)
    else:
        raise ValueError("method must be 'fft' or 'dft'")
    coefficients = coefficients[1:]                            # the level (k = 0) is left out
    waves = np.arange(1, len(coefficients) + 1)
    amplitude = 2 * np.abs(coefficients) / n
    if n % 2 == 0:
        amplitude[-1] /= 2                                     # the fastest speed has no mirror term
    per_word = waves / original_length
    spectrum = pd.DataFrame({
        "waves": waves,
        "per_word": per_word,
        "frequency": per_word * sample_rate,
        "period_words": original_length / waves,
        "period": 1 / (per_word * sample_rate),
        "amplitude": amplitude,
        "power": amplitude ** 2,
        "phase": np.angle(coefficients),
    })
    if freq_range is not None:
        low, high = freq_range
        keep = np.ones(len(spectrum), dtype=bool)
        if low is not None:
            keep &= spectrum["frequency"] >= low
        if high is not None:
            keep &= spectrum["frequency"] <= high
        spectrum = spectrum[keep].reset_index(drop=True)
    return spectrum


def top_waves(spectrum, top=5):
    """The `top` strongest waves of a spectrum (fourier_transform's table), strongest first,
    with each one's share of the total power."""
    table = spectrum.sort_values("power", ascending=False).head(top).copy()
    table["power_share"] = table["power"] / spectrum["power"].sum()
    return table.reset_index(drop=True)


def fast_share(spectrum):
    """Share of the power in the faster half of the speeds: near 1 = the curve is mostly word-to-word jitter,
    near 0 = mostly slow trends."""
    power = spectrum["power"].to_numpy()
    return float(power[len(power) // 2:].sum() / power.sum())


def smooth(curve, keep_waves=10, column="mean_cos"):
    """The curve rebuilt from its level and its `keep_waves` slowest waves only (a low-pass filter): its trend."""
    values = as_curve(curve, column)
    coefficients = np.fft.rfft(values)
    coefficients[keep_waves + 1:] = 0
    return np.fft.irfft(coefficients, n=len(values))


def power_density(spectrum, points):
    """power x curve length: a long and a short curve with the same jitter get the same height."""
    return spectrum["power"].to_numpy() * points


def band_powers(curve, bands=DEFAULT_BANDS, column="mean_cos", log=True):
    """Mean power density in `bands` equal frequency bands from 0 to 0.5 cycles per word (the Nyquist limit).
    Averaging inside a band smooths the noisy single-curve spectrum, and every curve gets the same `bands` numbers
    whatever its length: a fingerprint of how its swinging is spread over slow and fast waves.
    log=True returns log10 of the density (spectra span orders of magnitude). Empty bands are filled from neighbours."""
    values = as_curve(curve, column)
    spectrum = fourier_transform(values)
    density = power_density(spectrum, len(values))
    edges = np.linspace(0, 0.5, bands + 1)
    band = np.clip(np.digitize(spectrum["per_word"].to_numpy(), edges[1:-1], right=True), 0, bands - 1)
    result = np.full(bands, np.nan)
    for index in range(bands):
        inside = band == index
        if inside.any():
            result[index] = density[inside].mean()
    if np.isnan(result).any():                                  # very short curves: fill gaps by interpolation
        known = ~np.isnan(result)
        result = np.interp(np.arange(bands), np.flatnonzero(known), result[known])
    return np.log10(result + 1e-12) if log else result


def file_name(measurement):
    """A measurement name as a file/folder name: 'GloVe distance, top 5 guesses' -> 'glove_distance_top_5_guesses'."""
    return re.sub(r"_+", "_", "".join(ch if ch.isalnum() else "_" for ch in measurement.lower())).strip("_")


def write_csv(table, path, tries=5):
    """table.to_csv, retried briefly: on a Docker bind mount of a Windows folder, a file that another program
    (antivirus, an editor's indexer) has open for a moment fails with OSError 22."""
    for attempt in range(tries):
        try:
            table.to_csv(path, index=False)
            return
        except OSError:
            if attempt == tries - 1:
                raise
            time.sleep(0.5 * (attempt + 1))


def save_fourier(curves, folder, measurement, bands=DEFAULT_BANDS, prefix=""):
    """The Fourier results of one measurement's curves ({text name: curve}), saved in `folder`:
        <measurement>/<prefix><text>.csv   each text's spectrum (fourier_transform)
        <measurement>__summary.csv         one row per text (spectrum_table)
        <measurement>__bands.csv           one row per text: text, kind, band_00 .. (band_powers)
    The measurement's old files are replaced. Returns the bands table."""
    folder = Path(folder)
    name = file_name(measurement)
    spectra = folder / name
    if spectra.exists():
        shutil.rmtree(spectra)
    spectra.mkdir(parents=True)
    for text, curve in curves.items():
        write_csv(fourier_transform(curve), spectra / f"{prefix}{text}.csv")
    write_csv(spectrum_table(curves), folder / f"{name}__summary.csv")
    table = pd.DataFrame([band_powers(curve, bands=bands) for curve in curves.values()],
                         columns=[f"band_{index:02d}" for index in range(bands)])
    table.insert(0, "kind", [_kind(text) for text in curves])
    table.insert(0, "text", list(curves))
    write_csv(table, folder / f"{name}__bands.csv")
    return table


def spectrum_table(curves, length=None, column="mean_cos"):
    """One row per text: its strongest wave, its fast share and total power. `curves` = {text name: curve}.
    Each curve is used as it is (length=None): the period is in words and the fast share is a share, so they
    compare across lengths, and stretching a short curve would fill it with straight lines (no fast waves)."""
    rows = []
    for name, curve in curves.items():
        spectrum = fourier_transform(curve, length=length, column=column)
        strongest = top_waves(spectrum, top=1).iloc[0]
        rows.append({
            "text": name,
            "kind": _kind(name),
            "points": len(as_curve(curve, column)),
            "strongest wave (waves over text)": int(strongest["waves"]),
            "strongest wave period (words)": round(float(strongest["period_words"]), 1),
            "strongest wave power share": round(float(strongest["power_share"]), 3),
            "fast share": round(fast_share(spectrum), 3),
            "total power": round(float(spectrum["power"].sum()), 5),
        })
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------
# figures
# ------------------------------------------------------------------------------------------
def plot_fourier(curve, title="", keep_waves=10, top=3, column="mean_cos", color=None, sample_rate=None):
    """Two graphs for one curve:
        top     the curve, with its trend (rebuilt from the `keep_waves` slowest waves) drawn over it
        bottom  its spectrum: amplitude of every wave speed, the `top` strongest marked with their period
    sample_rate=None: x axes in samples (words) and waves over the curve, as before.
    sample_rate given: x axes in x units (e.g. seconds) and frequency (e.g. Hz).
    Returns the spectrum table."""
    values = as_curve(curve, column)
    spectrum = fourier_transform(values, sample_rate=sample_rate)
    strongest = top_waves(spectrum, top)
    color = color or KIND_COLORS.get(_kind(title), "#2a78d6")
    in_frequency = sample_rate is not None

    fig, (ax_curve, ax_spec) = plt.subplots(2, 1, figsize=(14, 6.5), gridspec_kw={"height_ratios": [1.1, 1]})
    positions = np.arange(len(values)) / sample_rate if in_frequency else np.arange(1, len(values) + 1)
    ax_curve.plot(positions, values, color=color, lw=0.9, alpha=0.55, marker="o", ms=2.2, label="curve")
    ax_curve.plot(positions, smooth(values, keep_waves), color="#0b0b0b", lw=2.0,
                  label=f"trend ({keep_waves} slowest waves)")
    ax_curve.set_xlabel(f"Time (sample rate {sample_rate:g})" if in_frequency
                        else "Measured word index (in reading order)", fontsize=9)
    ax_curve.legend(frameon=False, fontsize=9, loc="upper right")
    ax_curve.set_title(f"{title}  ({len(values)} points, fast share {fast_share(spectrum):.2f})".strip(),
                       loc="left", fontsize=11, fontweight="bold")

    x_column = "frequency" if in_frequency else "waves"
    x = spectrum[x_column]
    step = x.iloc[0]
    ax_spec.vlines(x, 0, spectrum["amplitude"], color=color, lw=1.2)
    for _index, wave in strongest.iterrows():
        label = (f"f={wave['frequency']:.3g}\n({wave['power_share']:.0%})" if in_frequency
                 else f"{wave['period_words']:.1f} words\n({wave['power_share']:.0%})")
        ax_spec.annotate(label, (wave[x_column], wave["amplitude"]), xytext=(0, 6), textcoords="offset points",
                         ha="center", fontsize=8, color="#0b0b0b")
    ax_spec.axvspan(x.iloc[-1] / 2, x.iloc[-1] + step / 2, color="#999999", alpha=0.08, lw=0)
    ax_spec.set_xlim(0, x.iloc[-1] + step)
    ax_spec.set_ylim(0, spectrum["amplitude"].max() * 1.3)
    ax_spec.set_xlabel("Frequency (cycles per x unit)   slow  ->  fast (shaded half)" if in_frequency else
                       "Wave speed (waves over the whole curve)   slow trends  ->  fast jitter (shaded half)",
                       fontsize=9)
    ax_spec.set_ylabel("Amplitude", fontsize=9)

    for ax in (ax_curve, ax_spec):
        ax.grid(axis="y", linestyle=":", alpha=0.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.tight_layout()
    plt.show()
    plt.close(fig)
    return spectrum


def plot_waveforms(kinds=None, frequency=None, points=DEFAULT_POINTS, sample_rate=None, **options):
    """One row per waveform: the signal (left) and its amplitude spectrum (right), all at the same frequency.
    frequency=None -> DEFAULT_FREQUENCY. Extra options (duty, noise, phase, amplitude) go to `waveform`."""
    kinds = WAVEFORMS if kinds is None else kinds
    frequency = DEFAULT_FREQUENCY if frequency is None else frequency
    sample_rate = DEFAULT_SAMPLE_RATE if sample_rate is None else sample_rate
    fig, axes = plt.subplots(len(kinds), 2, figsize=(14, 1.9 * len(kinds)), squeeze=False,
                             gridspec_kw={"width_ratios": [1.3, 1]})
    for row, kind in enumerate(kinds):
        values = waveform(kind, frequency=frequency, points=points, sample_rate=sample_rate, **options)
        spectrum = fourier_transform(values, sample_rate=sample_rate)
        ax_wave, ax_spec = axes[row]
        ax_wave.plot(np.arange(points) / sample_rate, values, color="#2a78d6", lw=1.2)
        ax_wave.set_ylabel(kind, fontsize=9, rotation=0, ha="right", va="center")
        ax_spec.vlines(spectrum["frequency"], 0, spectrum["amplitude"], color="#eb6834", lw=1.2)
        ax_spec.axvline(frequency, color="#0b0b0b", lw=0.8, ls=":")
        ax_spec.set_xlim(0, sample_rate / 2)
        for ax in (ax_wave, ax_spec):
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.tick_params(labelsize=7)
    axes[0, 0].set_title(f"Signal ({points} samples, sample rate {sample_rate:g})", loc="left", fontsize=10,
                         fontweight="bold")
    axes[0, 1].set_title(f"Amplitude spectrum (dotted line = frequency {frequency:.4g})", loc="left",
                         fontsize=10, fontweight="bold")
    axes[-1, 0].set_xlabel("Time", fontsize=9)
    axes[-1, 1].set_xlabel("Frequency (cycles per time unit)", fontsize=9)
    fig.tight_layout()
    plt.show()
    plt.close(fig)


def plot_spectra(curves, title="Spectra", column="mean_cos", by_kind=True, grid_points=100):
    """Several curves' spectra on one graph. `curves` = {text name: curve}, each used as it is.
    x = waves per measured word (lines up curves of any length); y = power density (power x curve length, so a
    long and a short curve with the same jitter sit at the same height). Colour = kind (factual / creative) from
    the text name; with by_kind=True each kind's average spectrum is drawn thick over its texts' thin ones."""
    fig, ax = plt.subplots(figsize=(14, 4.5))
    grid = np.linspace(0.0, 0.5, grid_points + 1)[1:]
    by_kind_density = {}
    for name, curve in curves.items():
        spectrum = fourier_transform(curve, column=column)
        density = power_density(spectrum, len(as_curve(curve, column)))
        kind = _kind(name)
        ax.plot(spectrum["per_word"], density, color=KIND_COLORS.get(kind, "#7a7a7a"),
                lw=0.7, alpha=0.25 if by_kind else 0.8, label=None if by_kind else name)
        by_kind_density.setdefault(kind, []).append(np.interp(grid, spectrum["per_word"], density))
    if by_kind:
        for kind, densities in by_kind_density.items():
            ax.plot(grid, np.mean(densities, axis=0), color=KIND_COLORS.get(kind, "#7a7a7a"), lw=2.4,
                    label=f"{kind or 'other'} average ({len(densities)} texts)")
    ax.set_xlim(0, 0.5)
    ax.set_xlabel("Wave speed (waves per measured word: 0.02 = one wave every 50 words, 0.5 = up and down "
                  "every 2 words)", fontsize=9)
    ax.set_ylabel("Power density", fontsize=9)
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
    ax.legend(frameon=False, fontsize=8, ncol=2 if not by_kind else 1)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    plt.show()
    plt.close(fig)


def _kind(name):
    """'factual' / 'creative' from a text name like 'factual_wiki_volcano'; '' otherwise."""
    for kind in KIND_COLORS:
        if str(name).startswith(kind):
            return kind
    return ""
