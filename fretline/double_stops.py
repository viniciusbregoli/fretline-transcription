"""Resolve bends with a second string still ringing in the same recording."""

from dataclasses import replace

import numpy as np

from .bend_path import GRID, harmonics, independent, refine, ridge, spectra
from .curves import HOP, PitchPath
from .spectrum import RATE

SMOOTH = np.exp(-0.5 * np.arange(-4, 5) ** 2)
SMOOTH /= SMOOTH.sum()


def pair_frames(frames, pitches, activity):
    """Use distinct strings when one pick sustains well past a second one."""
    grouped = frames.copy()
    for i in range(1, len(frames)):
        first, second = frames[i - 1:i + 1]
        if not 2 <= second - first <= 12 or pitches[i] == pitches[i - 1]:
            continue
        if i > 1 and grouped[i - 1] <= grouped[i - 2] + 1:
            continue
        if i + 1 < len(frames) and frames[i + 1] - second < 6:
            continue
        if max(pitches[i - 1], pitches[i]) < 45 or second + 8 > len(activity):
            continue
        quiet = activity[first + 2:second + 9, pitches[i - 1] - 40] < 0.8
        if not (quiet[1:] & quiet[:-1]).any():
            grouped[i] = first
    return grouped


def rise_time(magnitude, power, path, strength, note, held):
    """Require a glide between frets and independent energy from both notes."""
    delta = path - note.midi
    base = np.median(delta[2:7])
    high = np.flatnonzero(delta > max(0.7, base + 0.62))
    if len(high) < 10 or high[0] < 4 or abs(base) > 0.4:
        return None
    rise = int(high[0])
    if rise > round((note.end - note.time) * 100) + 10 or rise > round((held.end - note.time) * 100) + 7:
        return None
    top = np.percentile(delta, 90)
    if top - base < 0.73 or np.max(abs(delta[5:rise + 6] - delta[:rise + 1])) > 1:
        return None
    passing = np.flatnonzero((delta[:rise] > base + 0.14) & (delta[:rise] < base + 0.63))
    middle = (delta[:rise + 12] - base) / (top - base)
    if (len(passing) < 2 or np.min(abs(delta[:rise] - 0.5)) > 0.15
            or np.sum((middle > 0.3) & (middle < 0.82)) < 2):
        return None
    fixed = power[:, abs(GRID) < 0.2].max(axis=1)
    if np.mean((strength - fixed)[high]) < 0.023 or np.median(strength[high]) < 0.055:
        return None
    moving = independent(magnitude, path, held.midi)
    stable = independent(magnitude, held.midi, path)
    together = (moving > 0.07) & (stable > 0.075)
    if together[:rise + 5].sum() < 4 or not together[passing].any() or together[:rise + 4].mean() < 0.25:
        return None
    return rise


def crossing(path, peak, t, midi, rise, original):
    """A pick can be an artifact of crossing a fret on the way up or back."""
    delta = abs(path - midi)
    gain = peak[t:t + 4].max() / max(1e-8, peak[t - 4:t].max())
    if (t >= rise - 10 and gain < 1.22 and delta[t - 8] > 0.5
            and delta[t:t + 10].min() < 0.35 and delta[t - 5:t + 5].min() < 0.5
            and delta[t - 12:t + 4].max() < 1.4):
        return True
    return (midi > original and t >= rise - 3 and gain < 1.45 and delta[t:t + 5].min() < 0.8
            and delta[t - 5:t + 3].max() < 0.8 and delta[t - 14:t - 3].min() < 0.65)


def trace(samples, notes, index, companion):
    note, held = notes[index], notes[companion]
    start = round(note.time * 100)
    stop = min(round(len(samples) / HOP), start + 450)
    nearby = []
    for j in range(index + 1, len(notes)):
        other = notes[j]
        if other.time <= note.time + 0.06:
            continue
        at = round(other.time * 100)
        if at >= stop:
            break
        chord = j + 1 < len(notes) and notes[j + 1].time <= other.time + .06
        if chord or not 0 <= other.midi - note.midi <= 3 or at < start + 20:
            stop = at
            break
        nearby.append((j, at - start))
    if stop - start < 50 or stop < round(note.end * 100) - 6:
        return None

    magnitude = spectra(samples, start, stop)
    peak = magnitude.max(axis=1)
    quiet = np.flatnonzero(peak[15:] < max(1e-8, 0.015 * peak[2:15].max()))
    if len(quiet):
        magnitude = magnitude[:15 + quiet[0]]
    if len(magnitude) < 50:
        return None
    magnitude /= np.maximum(1e-8, peak[:len(magnitude), None])
    power = harmonics(magnitude, note.midi)
    path, strength = ridge(power, note.midi, held.midi)
    rise = rise_time(magnitude, power, path, strength, note, held)
    if rise is None:
        return None
    skipped = []
    for j, t in nearby:
        if t >= len(path):
            break
        if not crossing(path, peak, t, notes[j].midi, rise, note.midi):
            path = path[:t]
            break
        skipped.append(j)
    if len(path) < max(44, rise + 10, round(note.end * 100) - start - 2):
        return None
    clip = samples[start * HOP:(start + len(path)) * HOP]
    path = np.convolve(np.pad(path, 4, mode="symmetric"), SMOOTH, mode="valid")
    path = refine(clip, path, held.midi).clip(note.midi - 0.7, note.midi + 3.9)
    return path, skipped


def separate(samples, notes):
    """Keep one string's vibrato out of the other string's shared partials."""
    starts = np.array([round(n.time * 100) for n in notes])
    ends = np.array([round(n.end * 100) for n in notes])
    latest = np.maximum.accumulate(ends)
    for i in range(1, len(notes)):
        a, b = notes[i - 1:i + 1]
        start, stop = starts[i], min(ends[i - 1], ends[i], starts[i] + 450)
        if i + 1 < len(notes):
            stop = min(stop, starts[i + 1])
        if (a.guide or b.guide or a.string == b.string or abs(a.midi - b.midi) < 2
                or stop - start < 45 or starts[i] - starts[i - 1] > 24
                or (i > 1 and latest[i - 2] > start + 4)):
            continue
        magnitude = spectra(samples, start, stop)
        peak = magnitude.max(axis=1)
        magnitude /= np.maximum(1e-8, peak[:, None])
        audible = (independent(magnitude, a.midi, b.midi) > 0.07) & (independent(magnitude, b.midi, a.midi) > 0.07)
        if audible.mean() < 0.4:
            continue
        clip = samples[start * HOP:stop * HOP]
        for j, note, other in [(i - 1, a, b), (i, b, a)]:
            path = refine(clip, np.full(stop - start, note.midi, dtype=float), other.midi, width=608)
            if np.percentile(abs(path - note.midi), 95) < 0.5:
                notes[j] = replace(note, guide=PitchPath(int(start), tuple(path)))


def follow(samples, notes):
    """Keep the picked fret throughout a bend. Avoid merging across a new chord."""
    result = list(notes)
    removed = set()
    active = []
    upcoming = 0
    for i, note in enumerate(notes):
        if i in removed or result[i].guide or note.end - note.time < 0.08 - 1e-9:
            continue
        while upcoming < len(notes) and notes[upcoming].time < note.time + 0.14:
            active.append(upcoming)
            upcoming += 1
        active = [k for k in active if notes[k].end > note.time + 0.045]
        if len(active) != 2:
            continue
        j = active[0] if active[1] == i else active[1]
        held = result[j]
        if (j in removed or held.guide or held.time > note.time + 0.06
                or held.string == note.string or abs(held.midi - note.midi) < 2):
            continue
        measured = trace(samples, notes, i, j)
        if measured is None:
            continue
        path, skipped = measured
        start = round(note.time * 100)
        end = min(len(samples) / RATE, (start + len(path)) / 100)
        removed.update(skipped)
        result[i] = replace(note, end=end, guide=PitchPath(start, tuple(path)))
        # A discarded attack on the other string can have cut its release
        # short. Keep it sounding through a unison on that same pitch.
        for index in skipped:
            event = notes[index]
            if event.string == held.string and event.midi == held.midi and event.time == held.end:
                held = replace(held, end=min(event.end, end))
                result[j] = held
        # A shared harmonic can copy the bend onto the stationary string.
        # Refit just the overlap with the measured motion as a nuisance tone.
        a = max(start, round(held.time * 100))
        b = min(start + len(path), round(held.end * 100))
        if b - a >= 15:
            center = np.full(b - a, held.midi, dtype=float)
            companion = refine(samples[a * HOP:b * HOP], center, path[a - start:b - start], width=608)
            result[j] = replace(held, guide=PitchPath(a, tuple(companion)))
    sounding = [note for i, note in enumerate(result) if i not in removed]
    separate(samples, sounding)
    return sounding
