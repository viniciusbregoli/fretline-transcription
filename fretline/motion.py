"""Describe pitch motion within a detected note, without assuming the player's technique."""

import numpy as np


def motion(cents, hop):
    """Return a candidate bend height and vibrato rate for a continuous stretch."""
    if len(cents) < 0.16 / hop:
        return 0, 0
    curve = np.asarray(cents)
    # Ignore abrupt pitch changes and tracking gaps instead of joining voices.
    delta = np.diff(curve)
    jumps = np.flatnonzero((abs(delta) > 55) | ~np.isfinite(delta)) + 1
    segments = np.split(curve, jumps)
    bend, vibrato = 0, 0
    for part in segments:
        if len(part) < 0.16 / hop or not np.isfinite(part).all():
            continue
        start = np.median(part[:4])
        rise = np.percentile(part, 90) - start
        if abs(start) < 60 and 75 <= rise <= 350:
            bend = max(bend, round(rise))
        if len(part) * hop < 0.35:
            continue
        # Remove slow pitch drift before looking for at least two cycles.
        t = np.arange(len(part)) * hop
        centered = part - np.polyval(np.polyfit(t, part, 1), t)
        bins = max(512, len(t))
        spec = abs(np.fft.rfft(centered * np.hanning(len(t)), n=bins))
        freq = np.fft.rfftfreq(bins, hop)
        spec[freq < 3] = 0
        peak = spec.argmax()
        if 4 <= freq[peak] <= 9 and freq[peak] * len(t) * hop >= 2 and spec[peak] * 4 / len(part) > 12:
            vibrato = round(float(freq[peak]), 1)
    return bend, vibrato
