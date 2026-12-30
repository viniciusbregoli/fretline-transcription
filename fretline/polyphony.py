"""Decode independent pitch activations into notes on six physical strings."""

from dataclasses import dataclass, field
from itertools import permutations

import numpy as np

from . import double_stops
from .curves import PitchPath, follow_bends, melody
from .fingering import HANDS, MOVE, OPEN, Note, position_costs
from .inharmonicity import string_scores
from .network import predict
from .spectrum import HOP, PITCHES, RATE, resample, spectrum
from .timbre import string_probabilities

STEP = HOP / RATE
THRESHOLD = 0.875
SHAPES = [np.asarray(list(permutations(range(6), count))) for count in range(7)]


@dataclass(frozen=True)
class TimedNote(Note):
    end: float
    guide: PitchPath | None = field(default=None, kw_only=True, repr=False)


def candidates(logits, duration, threshold):
    """Require a local attack peak and some sustained energy at the same pitch."""
    attack = logits[:, :, 0]
    activity = 1 / (1 + np.exp(-logits[:, :, 1].clip(-50, 50)))
    peaks = np.pad(attack, ((2, 2), (0, 0)), constant_values=-np.inf)
    # The first frame wins on a plateau.
    mask = ((attack > peaks[:-4]) & (attack > peaks[1:-3]) &
            (attack >= peaks[3:-1]) & (attack >= peaks[4:]))
    t, p = np.nonzero(mask & (attack >= 0))
    frames = np.minimum(t[:, None] + np.arange(8), len(logits) - 1)
    sustain = activity[frames[:, :5], p[:, None]].mean(axis=1)
    strength = (0.5 + 0.5 * sustain) / (1 + np.exp(-attack[t, p]))
    keep = (strength >= threshold) & (t * STEP < duration)
    t, p = t[keep], p[keep]
    scores = logits[frames[keep], p[:, None], 2:]
    probabilities = np.exp(scores - scores.max(axis=2, keepdims=True))
    strings = (probabilities / probabilities.sum(axis=2, keepdims=True)).mean(axis=1)
    return t, p, strength[keep], strings, activity


def chord_shapes(indices, playable, strength):
    """Keep the strongest attacks for which a distinct string assignment exists."""
    chosen = []
    shapes = SHAPES[0]
    for i in sorted(indices, key=lambda i: -strength[i]):
        if len(chosen) == 6:
            break
        attempt = chosen + [i]
        positions = SHAPES[len(attempt)]
        valid = playable[attempt, positions].all(axis=1)
        if valid.any():
            shapes = positions[valid]
            chosen = attempt
    return chosen, shapes


def release_frames(activity, frames, pitches):
    """Find the first two quiet frames before considering reuse of a string."""
    quiet = activity < 0.8
    ends = np.full(activity.shape, len(activity), dtype=int)
    ends[:-1] = np.where(quiet[:-1] & quiet[1:], np.arange(len(quiet) - 1)[:, None], len(activity))
    np.minimum.accumulate(ends[::-1], axis=0, out=ends[::-1])
    return ends[np.minimum(frames + 2, len(activity) - 1), pitches]


def fingering(frames, pitches, strength, strings, weight=1.25, open_cost=0.5, window=1,
              *, releases=None, groups=None, calibrated=False):
    """Choose one hand position per chord, with a separate string per note."""
    costs = position_costs(pitches)
    costs = np.where((pitches[:, None] == OPEN)[:, None, :], open_cost, costs)
    costs -= weight * strings[:, None, :]
    playable = np.isfinite(costs[:, 0, :])
    groups = frames if groups is None else groups
    # With a profile, let a run of strong votes move the hand across the
    # neck. Beyond a five-fret shift the player already has to reposition.
    move = 0.75 * np.minimum(MOVE, 5) if calibrated else MOVE
    bias = (0.04 if calibrated else 0.01) * HANDS
    best = np.zeros(len(HANDS))
    held = np.full((len(HANDS), 6), -1, dtype=int)
    back = []
    start = 0
    while start < len(frames):
        stop = np.searchsorted(groups, groups[start] + window, side="right")
        transitions = best + move
        previous = transitions.argmin(axis=1)
        # Keep one history per hand position. A different pitch on a ringing
        # string would cut it short, but a repeated pick is free to reuse it.
        held = held[previous]
        if releases is not None:
            overlap = releases[held] - frames[start:stop, None, None] - 1
            different = (held >= 0) & (pitches[held] != pitches[start:stop, None, None])
            costs[start:stop] += 0.25 * overlap.clip(0, 6) * different
        if stop == start + 1:
            indices = [start]
            local = costs[start].min(axis=1)
            choices = costs[start].argmin(axis=1)[:, None]
        else:
            indices, shapes = chord_shapes(range(start, stop), playable, strength)
            alternatives = costs[indices, :, shapes].sum(axis=1)
            choices = shapes[alternatives.argmin(axis=0)]
            local = alternatives.min(axis=0)
        held[np.arange(len(HANDS))[:, None], choices] = indices
        back.append((indices, choices, previous))
        best = local + bias + transitions.min(axis=1)
        start = stop
    assignment = np.zeros(len(frames), dtype=int)
    hand = best.argmin()
    for indices, choices, previous in reversed(back):
        assignment[indices] = choices[hand] + 1
        hand = previous[hand]
    return assignment


def decode(logits, duration, threshold=THRESHOLD, *, samples=None, profile=None, examples=None, pairs=False):
    frames, p, strength, strings, activity = candidates(logits, duration, threshold)
    pitches = PITCHES[p]
    groups = double_stops.pair_frames(frames, pitches, activity) if pairs else frames
    releases = release_frames(activity, frames, p)
    calibrated = profile is not None or examples is not None
    if calibrated:
        if samples is None:
            raise ValueError("A string profile needs the 16 kHz waveform")
        if profile is not None:
            spacing = string_scores(samples, frames, pitches, profile.stretch)
        else:
            spacing = string_probabilities(samples, frames, pitches, examples)
        # The network still helps where a muted pluck has few measurable peaks.
        strings = 3 * spacing + 0.5 * strings
    assignment = fingering(frames, pitches, strength, strings, weight=1 if calibrated else 1.25,
                           releases=releases, groups=groups, calibrated=calibrated)
    notes = []
    free_until = [duration] * 6
    for i in reversed(range(len(frames))):
        string = int(assignment[i])
        if not string:
            continue
        frame = int(frames[i])
        onset = frame * STEP
        end = free_until[string - 1]
        if releases[i] < len(activity):
            end = min(end, int(releases[i]) * STEP)
        notes.append(TimedNote(onset, int(pitches[i]), string, end))
        free_until[string - 1] = onset
    return notes[::-1]


def analyze(samples, rate, model, *, profile=None, pairs=False):
    x = resample(samples, rate)
    notes = decode(predict(spectrum(x, RATE), model), len(samples) / rate, samples=x, profile=profile,
                   examples=getattr(model, "string_profiles", None), pairs=pairs)
    pitch = melody(x, notes)
    notes = follow_bends(x, notes, pitch)
    if pairs:
        notes = double_stops.follow(x, notes)
    return notes, x, pitch


def transcribe(samples, rate, model, *, profile=None, pairs=False):
    return analyze(samples, rate, model, profile=profile, pairs=pairs)[0]
