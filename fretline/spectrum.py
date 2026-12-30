"""Spectral features for the guitar note and string network."""

import numpy as np

RATE = 16000
HOP = 320
PITCHES = np.arange(40, 87)
FREQUENCIES = 440 * 2 ** ((28 + np.arange(324) / 3 - 69) / 12)


def resample(samples, rate):
    """Convert to 16 kHz with a windowed sinc low-pass filter."""
    x = np.asarray(samples, dtype=np.float32)
    if rate == RATE or not len(x):
        return x
    if rate < RATE:
        raise ValueError("Use audio at 16 kHz or higher")
    divisor = np.gcd(rate, RATE)
    up, down = RATE // divisor, rate // divisor
    # Only the fractional part of each sample time changes the filter.
    radius = int(np.ceil(8 * down / up))
    offsets = np.arange(-radius, radius + 1)
    phase = (np.arange(up)[:, None] / up - offsets) * up / down
    kernels = np.sinc(phase) * np.sinc(phase / 8) * (abs(phase) < 8)
    kernels /= kernels.sum(axis=1, keepdims=True)
    kernels = kernels.astype(np.float32)
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(x, radius), len(offsets))
    output = np.empty((len(x) * up + down - 1) // down, dtype=np.float32)
    for first in range(0, len(output), 8192):
        part = output[first:first + 8192]
        index, phase = np.divmod((first + np.arange(len(part))) * down, up)
        part[:] = np.einsum("ij,ij->i", windows[index], kernels[phase])
    return output


def spectrum(samples, rate):
    """One short and one long spectrum on a common pitch grid every 20 ms."""
    x = resample(samples, rate)
    if not len(x):
        return np.empty((0, 2 * len(FREQUENCIES)), dtype=np.float32)
    x = x / max(1e-5, np.sqrt(np.mean(x ** 2)))
    features = np.empty((len(x) // HOP + 1, 2, len(FREQUENCIES)), dtype=np.float32)
    for column, (size, bins) in enumerate([(2048, 4096), (640, 1024)]):
        frames = np.lib.stride_tricks.sliding_window_view(np.pad(x, size // 2), size)[::HOP]
        taper = np.hanning(size).astype(np.float32) * 400 / size
        index = np.minimum(FREQUENCIES * bins / RATE, bins / 2)
        left = index.astype(int)
        right = np.minimum(left + 1, bins // 2)
        fraction = (index - left).astype(np.float32)
        for first in range(0, len(frames), 256):
            batch = frames[first:first + 256]
            mag = np.abs(np.fft.rfft(batch * taper, n=bins, axis=1))
            # Partials above Nyquist have no spectral evidence.
            mag[:, -1] = 0
            amplitude = mag[:, left] * (1 - fraction) + mag[:, right] * fraction
            features[first:first + len(batch), column] = np.log1p(amplitude)
    return features.reshape(len(features), -1)


def partial_indices(*, extended=False):
    """Gather the fundamental, neighboring frequencies and overtones for each pitch."""
    base = (PITCHES[:, None] - 28) * 3
    if extended:
        # Also inspect competing fundamentals and their shared partials. A
        # strong third harmonic alone is weak evidence for a separate pick.
        ratios = [1/3, 1/2, 2/3, 1, 4/3, 1.5, 2, 2.5, *range(3, 17)]
        offsets = [-2, -1, 0, 1, 2]
        short_count = 12
    else:
        ratios = [0.5, 1, 1.5, *range(2, 11)]
        offsets = [-3, -1, 0, 1, 3]
        short_count = 8
    centers = np.rint(36 * np.log2(ratios)).astype(int)
    long = (centers[:, None] + offsets).ravel()
    short = (centers[:short_count, None] + [-2, 0, 2]).ravel()
    n = len(FREQUENCIES)
    return np.c_[(base + long).clip(0, n - 1), (base + short).clip(0, n - 1) + n]
