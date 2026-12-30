"""Trace one moving string past the overtones of another, including near unison."""

import numpy as np

from .curves import HOP
from .spectrum import RATE

SIZE = 1280
BINS = 4096
PARTIALS = np.arange(1, 7)
GRID = np.arange(-13, 77) / 20
STEPS = np.arange(-4, 5)
NEIGHBORS = np.clip(STEPS[:, None] + np.arange(len(GRID)), 0, len(GRID) - 1)


def frequency(midi):
    return 440 * np.exp2((midi - 69) / 12)


def spectra(samples, start, stop):
    """Limit the extra spectrum to the two notes under consideration."""
    left, right = start * HOP - SIZE // 2, (stop - 1) * HOP + SIZE // 2
    clip = np.pad(samples[max(0, left):right], (max(0, -left), max(0, right - len(samples))))
    windows = np.lib.stride_tricks.sliding_window_view(clip, SIZE)[::HOP]
    return np.abs(np.fft.rfft(windows * np.hanning(SIZE), n=BINS, axis=1))


def harmonics(magnitude, midi):
    bins = frequency(midi + GRID[:, None]) * PARTIALS * (BINS / RATE)
    k = np.minimum(bins.astype(int), BINS // 2 - 1)
    power = magnitude[:, k] + (bins - k) * (magnitude[:, k + 1] - magnitude[:, k])
    return np.where(bins < BINS // 2, power, 0).mean(axis=2)


def independent(magnitude, midi, other):
    """Check that this pitch has a partial outside the other note's peaks."""
    bins = frequency(np.asarray(midi)[..., None]) * PARTIALS * (BINS / RATE)
    neighbor = frequency(np.asarray(other)[..., None]) * (BINS / RATE)
    distance = abs(bins - np.maximum(1, np.rint(bins / neighbor)) * neighbor)
    usable = (distance >= 5) & (bins < BINS // 2 - 2)
    k = np.rint(bins).astype(int).clip(1, BINS // 2 - 1)
    return np.where(usable, magnitude[np.arange(len(magnitude))[:, None], k], 0).max(axis=1)


def ridge(power, midi, companion):
    """Find the most likely path in 5 cent steps, limiting speed to 20 cents per frame."""
    # A strong stationary note should not pull the path all the way to unison
    # when the player stops a few cents short.
    discount = np.clip((0.85 - abs(midi + GRID - companion)) / 0.25, 0, 1)
    preference = np.minimum((GRID / 0.65) ** 2, 1) * 0.013
    cost = 0.017 * (STEPS / 2) ** 2
    previous = -3 * np.maximum(abs(GRID) - 0.3, 0)
    columns = np.arange(len(GRID))
    back = np.empty(power.shape, dtype=np.uint8)
    for t, row in enumerate(power * (1 - 0.36 * discount) - preference):
        score = previous[NEIGHBORS] - cost[:, None]
        best = score.argmax(axis=0)
        back[t] = NEIGHBORS[best, columns]
        previous = row + score[best, columns]

    path = np.empty(len(power), dtype=int)
    path[-1] = previous.argmax()
    for t in range(len(path) - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    frames = np.arange(len(power))
    center = power[frames, path]
    left = power[frames, np.maximum(path - 1, 0)]
    right = power[frames, np.minimum(path + 1, len(GRID) - 1)]
    shift = 0.5 * (right - left) / np.maximum(1e-7, 2 * center - left - right)
    return midi + GRID[path] + shift.clip(-0.5, 0.5) / 20, center


def average(values, width, at):
    # Two box averages apply a triangular taper. Sample the second pass
    # directly at the 10 ms frame centers to keep memory bounded.
    for locations in (np.arange(len(values)), at):
        total = np.empty((len(values) + 1, values.shape[1]), dtype=values.dtype)
        total[0] = 0
        np.cumsum(values, axis=0, out=total[1:])
        left = locations - width // 2
        values = (total[np.minimum(len(values), left + width)] - total[np.maximum(0, left)]) / width
    return values


def oscillator(frequencies, overtones, count):
    hz = np.interp(np.arange(count), np.arange(len(frequencies)) * HOP, frequencies)
    phase = -2 * np.pi / RATE * np.cumsum(hz)[:, None] * overtones
    return np.cos(phase) + 1j * np.sin(phase)


def refine(samples, path, companion, *, width=560):
    """Use phase drift to refine pitch, fitting two sinusoids per partial."""
    at = np.arange(len(path)) * HOP
    a = np.arange(1, 5)
    ref = frequency(np.broadcast_to(companion, path.shape))
    neighbor = np.maximum(1, np.rint(np.median(frequency(path)) * a / np.median(ref)))
    other = oscillator(ref, neighbor, len(samples))
    other_level = average(samples[:, None] * other, width, at)
    for _ in range(2):
        hz = frequency(path)
        carrier = oscillator(hz, a, len(samples))
        level = average(samples[:, None] * carrier, width, at)
        cross = average(carrier * np.conj(other), width, at)
        # Regularize the two-amplitude fit near unison, where the individual
        # contributions cannot be recovered from a mono recording.
        separation = 1.04 - abs(cross) ** 2
        signal = (level - cross * other_level / 1.04) / separation
        change = np.angle(signal[1:] * np.conj(signal[:-1])) * (100 / (2 * np.pi)) / a
        delta = np.pad(change, ((1, 1), (0, 0)), mode="edge")
        error = 12 * np.log2(np.maximum(0.1, 1 + (delta[1:] + delta[:-1]) / (2 * hz[:, None])))
        weight = abs(signal) * np.sqrt(a) * separation * np.exp(-0.5 * (error / 0.18) ** 2)
        path = path + (error * weight).sum(axis=1) / np.maximum(1e-9, weight.sum(axis=1))
    return path
