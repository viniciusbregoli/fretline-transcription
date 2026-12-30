"""Check a proposed string against the overtones of a moving note."""

from dataclasses import replace

import numpy as np

from .curves import HOP
from .fingering import OPEN
from .inharmonicity import WINDOW, agreement, partial_pairs
from .timbre import SCALES, profile_votes, profile_weights


def follow_pitch(samples, note):
    """Resample short windows at the picked pitch, retaining partial spacing."""
    start = round(note.time * 100) * HOP
    curve = np.asarray(note.curve, dtype=float)
    voiced = np.flatnonzero(np.isfinite(curve))
    if len(voiced) < 16:
        return None
    # A four-semitone descent needs up to 1.26 times as many input samples.
    stop = min(len(curve) * HOP, 32 * HOP + int(np.ceil(WINDOW * 2 ** (4 / 12))))
    signal = samples[start:start + stop]
    times = np.arange(len(signal))
    motion = np.interp(times / HOP, voiced, curve[voiced]) - note.midi
    phase = np.cumsum(2 ** (motion / 12))
    offsets = np.arange(0, min(33, len(signal) // HOP - 11), 4) * HOP
    if len(offsets) < 2:
        return None
    grid = phase[offsets, None] + np.arange(WINDOW)
    windows = np.interp(grid, phase, signal, right=0)
    # At the same fret, raising the pitch increases tension and reduces
    # the expected stretch. Undoing pitch motion alone would miss this.
    tension = 2 ** (-motion[offsets + WINDOW // 2] / 6)
    return windows, tension


def string_votes(samples, note, slopes):
    measured = follow_pitch(samples, note)
    if measured is None:
        return None
    windows, tension = measured
    pairs = partial_pairs(windows, np.full(len(windows), note.midi))
    stretched = tension[:, None, None] * slopes.ravel()[None, :, None]
    fit = agreement(tuple(p[:, None, :] for p in pairs), stretched)
    return fit.mean(axis=0).reshape(slopes.shape)


def check_strings(samples, notes, profile, examples):
    """Keep the hand search unless the moving string gives stronger evidence."""
    if profile is None and examples is None:
        return notes
    # Sliding changes the sounding length. The tension adjustment here assumes a fixed fret.
    moving = [i for i, n in enumerate(notes) if not n.slide and (n.bend or n.prebend or (profile is not None and n.vibrato))]
    if not moving:
        return notes
    if profile is not None:
        slopes = np.asarray(profile.stretch)
    else:
        frames = np.array([round(n.time * 100) // 2 for n in notes])
        pitches = np.array([n.midi for n in notes])
        votes = profile_votes(samples, frames, pitches, examples)
        weights, _ = profile_weights(votes, pitches)
        slopes = examples[:, None, :] * SCALES[None, :, None]

    result = list(notes)
    for i in moving:
        note = notes[i]
        votes = string_votes(samples, note, slopes)
        if votes is None:
            continue
        if profile is None:
            # Share the instrument across the phrase. Allow the effective
            # tension of an individual bend to vary within its profile.
            votes = weights.sum(axis=1) @ votes.max(axis=1)
        fret = note.midi - OPEN
        legal = (fret > 0) & (fret <= 22)
        if not np.any(legal):
            continue
        close = legal & (votes >= votes[legal].max() - .04)
        best = np.argmin(np.where(close, abs(fret - note.fret), np.inf))
        if votes[best] > votes[note.string - 1] + .15:
            result[i] = replace(note, string=int(best + 1))
    return result
