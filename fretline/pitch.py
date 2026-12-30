"""Estimate a single fundamental frequency per frame of guitar audio."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PitchFrame:
    time: float
    hz: float | None
    periodicity: float
    event_index: int | None


def periods(frames, rate, midi):
    """Find peaks of the normalized autocorrelation and refine the lag between samples."""
    size = frames.shape[1]
    # Leave room for tuning deviations below low E and bends above fret 22.
    first, last = round(rate / 1500), round(rate / 75)
    frames = frames - frames.mean(axis=1, keepdims=True)
    bins = 1 << (size + last).bit_length()
    spectrum = np.fft.rfft(frames, n=bins, axis=1)
    corr = np.fft.irfft(np.abs(spectrum) ** 2, n=bins, axis=1)
    energy = np.pad(np.cumsum(frames ** 2, axis=1), ((0, 0), (1, 0)))
    lags = np.arange(first - 1, last + 2)
    # Account for unequal overlap as the lag grows.
    norm = energy[:, size - lags] + energy[:, -1:] - energy[:, lags]
    score = 2 * corr[:, lags] / np.maximum(norm, 1e-12)
    left, middle, right = score[:, :-2], score[:, 1:-1], score[:, 2:]
    # Compare interpolated heights too. A high note may have a half-sample
    # period while its octave below lands exactly on a sample.
    peak = (middle > left) & (middle >= right)
    shift = np.zeros_like(middle)
    np.divide(0.5 * (right - left), 2 * middle - left - right, out=shift, where=peak)
    peaks = np.where(peak, middle + 0.25 * shift * (right - left), 0)
    # Prefer the latest detected note when several periods fit. A bend can
    # still move continuously, and a bad attack estimate can be overruled.
    ranked = np.where(peaks >= 0.5, peaks, 0)
    rows, cols = np.nonzero(ranked)
    hz = rate / (first + cols + shift[rows, cols])
    distance = np.abs(69 + 12 * np.log2(hz / 440) - midi[rows])
    ranked[rows, cols] += 0.2 * np.maximum(0, 1 - distance / 5)
    # Multiples of the fundamental period can produce equally strong peaks.
    threshold = 0.8 * ranked.max(axis=1, keepdims=True)
    index = (ranked >= threshold).argmax(axis=1)
    rows = np.arange(len(frames))
    lag = first + index + shift[rows, index]
    strength = np.where(ranked[rows, index] > 0, np.minimum(peaks[rows, index], 1), 0)
    voiced = (strength >= 0.5) & (energy[:, -1] > size * 1e-9)
    return lag, strength, voiced


def track_pitch(samples, rate, events=()):
    """Track pitch every 10 ms, optionally guided by sorted (onset, MIDI) events."""
    size = round(rate * 0.04)
    hop = round(rate * 0.01)
    padded = np.pad(samples, (size // 2, size - size // 2))
    frames = np.lib.stride_tricks.sliding_window_view(padded, size)[:-1:hop]
    onsets = np.array([t for t, _ in events])
    # Index -1 covers frames before the first attack, including empty detections.
    pitches = np.array([midi for _, midi in events] + [np.inf])
    for start in range(0, len(frames), 256):
        batch = frames[start:start + 256]
        times = (start + np.arange(len(batch))) * hop / rate
        indices = np.searchsorted(onsets, times, side="right") - 1
        lag, strength, voiced = periods(batch, rate, pitches[indices])
        for i, period in enumerate(lag):
            hz = float(rate / period) if voiced[i] else None
            index = int(indices[i]) if indices[i] >= 0 else None
            yield PitchFrame(float(times[i]), hz, float(strength[i]), index)
