"""Compare the spacing of a pluck's overtones to a particular set of strings."""

import numpy as np

from .spectrum import HOP, RATE

WINDOW = 2048
BINS = 2 * WINDOW
PARTIALS = np.arange(1, 17)
LOW, HIGH = np.triu_indices(len(PARTIALS), 1)


def peaks(windows, pitches):
    """Return amplitude, cents from an ideal harmonic and peak quality."""
    spectrum = np.abs(np.fft.rfft(windows * np.hanning(WINDOW), n=BINS, axis=1))
    spectrum[:, -1] = 0
    center = 440 * 2 ** ((pitches[:, None] - 69) / 12) * PARTIALS * BINS / RATE
    radius = center * np.minimum(0.045, 0.38 / PARTIALS)
    rows = np.arange(len(pitches))[:, None]
    # A coarse search followed by single bins covers stretched high partials.
    peak = center
    for offsets in (radius[..., None] * np.linspace(-1, 1, 25), np.arange(-6, 7)):
        bins = np.rint(peak[..., None] + offsets).astype(int).clip(1, BINS // 2 - 1)
        values = spectrum[rows[..., None], bins]
        peak = np.take_along_axis(bins, values.argmax(axis=2, keepdims=True), axis=2)[..., 0]

    left, mid, right = (np.log(np.maximum(spectrum[rows, peak + j], 1e-12)) for j in (-1, 0, 1))
    curvature = 2 * mid - left - right
    shift = (0.5 * (right - left) / np.maximum(1e-8, curvature)).clip(-0.5, 0.5)
    cents = 1200 * np.log2((peak + shift) / center)
    valid = (center < BINS // 2) & (mid > left) & (mid >= right) & (abs(cents) < 90)
    amplitude = np.where(valid, np.exp(mid + 0.25 * (right - left) * shift), 0)

    # Another note ringing nearby may have a stronger partial. Prefer isolated
    # peaks whose curvature fits a sinusoid in the Hann window.
    adjacent = (peak[..., None] + [-8, -6, -4, 4, 6, 8]).clip(0, BINS // 2)
    neighbor = spectrum[rows[..., None], adjacent].max(axis=2)
    isolation = amplitude / np.maximum(np.hypot(amplitude, neighbor), 1e-12)
    shape = 1 / np.hypot(1, (4 * curvature - 1.35) / 0.45)
    return amplitude, cents, isolation * shape


def pair_measurements(samples, frames, pitches):
    """Yield bounded batches of pitch differences between partials of each note."""
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(samples, (0, WINDOW)), WINDOW)
    for start in range(0, len(frames), 64):
        batch = slice(start, start + 64)
        pitch = pitches[batch]
        yield partial_pairs(windows[frames[batch] * HOP], pitch)


def partial_pairs(windows, pitch):
    amplitude, cents, quality = peaks(windows, pitch)
    relative = amplitude / np.maximum(amplitude.max(axis=1, keepdims=True), 1e-12)
    strength = np.sqrt(relative) * quality * PARTIALS

    # Subtraction cancels a note's tuning offset. Stretch grows roughly
    # with squared partial number and squared fundamental frequency.
    delta = cents[:, HIGH] - cents[:, LOW]
    ratio = 2 ** ((pitch[:, None] - 64) / 6)
    scale = (PARTIALS[HIGH] ** 2 - PARTIALS[LOW] ** 2) * ratio
    weights = strength[:, LOW] * strength[:, HIGH] * np.minimum(scale / 50, 1)
    weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1e-12)
    tolerance = (1 + 2 / PARTIALS[LOW] ** 1.15) / np.sqrt(np.minimum(1, ratio))
    return delta, scale, weights, tolerance


def agreement(pairs, slope):
    """Weight pairs by how closely they follow a candidate string's stretch."""
    delta, scale, weights, tolerance = pairs
    expected = scale * slope
    residual = (delta - expected) / (tolerance + 0.07 * abs(expected))
    return (weights / (1 + residual ** 2)).sum(axis=-1)


def measure(samples, frames, pitches):
    """Estimate a stretch coefficient per pluck, normalized to MIDI 64."""
    result = np.empty((len(frames), 2))
    start = 0
    for pairs in pair_measurements(samples, frames, pitches):
        delta, scale, weights, _ = pairs
        slopes = delta / scale
        order = slopes.argsort(axis=1)
        cumulative = np.cumsum(np.take_along_axis(weights, order, axis=1), axis=1)
        rows = np.arange(len(order))
        median = slopes[rows, order[rows, (cumulative >= 0.5).argmax(axis=1)]]
        confidence = agreement(pairs, median[:, None])
        result[start:start + len(rows)] = np.column_stack([median, confidence])
        start += len(rows)
    return result


def string_scores(samples, frames, pitches, profile):
    """Score strings using only the waveform, candidate pitches and calibration."""
    scores = np.empty((len(frames), 6))
    start = 0
    for pairs in pair_measurements(samples, frames, pitches):
        votes = np.column_stack([agreement(pairs, slope) for slope in profile])
        weights = np.exp(12 * votes)
        scores[start:start + len(votes)] = weights / weights.sum(axis=1, keepdims=True)
        start += len(votes)
    return scores
