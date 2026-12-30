"""Follow pitch motion within notes and separate overtones of ringing strings."""

from dataclasses import dataclass, replace

import numpy as np

from .audio import continues_note
from .pitch import track_pitch
from .spectrum import RATE

HOP = RATE // 100


@dataclass(frozen=True)
class PitchPath:
    """A measured fragment starting at an absolute 10 ms frame."""
    start: int
    values: tuple[float, ...]


def melody(samples, notes):
    """Measure the dominant voice on the 16 kHz waveform in fractional MIDI."""
    events = [(n.time, n.midi) for n in notes]
    hz = np.array([f.hz or np.nan for f in track_pitch(samples, RATE, events)])
    return 69 + 12 * np.log2(hz / 440)


def follow_bends(samples, notes, pitch):
    """Continue an isolated pluck through a gradual rise across the release estimate."""
    result = []
    i = 0
    while i < len(notes):
        note = notes[i]
        i += 1
        start, end = round(note.time * 100), round(note.end * 100)
        overlap = bool(result) and result[-1].end > note.time + 0.02
        result.append(note)
        if overlap or end - start < 5 or end + 12 > len(pitch):
            continue
        if i < len(notes) and notes[i].time < note.time + 0.08:
            continue

        # On fast bends, the attack classifier can hear the next fret already.
        early = pitch[start + 1:start + 4]
        if not np.isfinite(early).all():
            continue
        anchor = round(float(np.median(early)))
        if not (note.midi - 1 <= anchor <= note.midi and note.fret >= note.midi - anchor):
            continue
        first = start + 2
        last = first + 1
        following = i
        while (last < len(pitch) and abs(pitch[last] - pitch[last - 1]) <= 0.3
               and abs(pitch[last] - anchor) < 3.7):
            if following < len(notes) and round(notes[following].time * 100) <= last:
                other = notes[following]
                chord = following + 1 < len(notes) and notes[following + 1].time - other.time < 0.06
                # The attack window can fire just before the pitch reaches the next fret.
                near = np.any(abs(pitch[last:last + 4] - other.midi) <= 1)
                if (chord or not 0 < other.midi - anchor <= 3 or not near
                        or not continues_note(samples, RATE, last * HOP, other.midi)):
                    break
                following += 1
            last += 1
        if last - end < 12 or last - first < 20:
            continue
        if following > i and notes[following - 1].time > (last - 6) * 0.01:
            continue
        # Reject quick jumps, small tuning changes and releases into a repeated pick.
        rise = pitch[first:last] - anchor
        if (np.percentile(rise, 90) < 0.7 or np.mean(pitch[end:end + 12]) - anchor < 0.4
                or np.max(abs(rise[5:] - rise[:-5])) > 1.1
                or np.sum((rise > 0.15) & (rise < 0.9)) < 5):
            continue
        result[-1] = replace(note, midi=anchor, end=min(last / 100, len(samples) / RATE))
        i = following
    return result


def partials(magnitude, frames, midi):
    """Measure the offset, strength and frequency of each nearby partial."""
    bins = (magnitude.shape[1] - 1) * 2
    centers = 440 * 2 ** ((midi - 69) / 12)[:, None] * np.arange(1, 9) * bins / RATE
    # Search on both sides of the expected pitch, then refine each spectral peak.
    radii = centers * (2 ** (0.6 / 12) - 1) + 1.5
    peaks = centers
    for offsets in [radii[..., None] * np.linspace(-1, 1, 13), np.arange(-3, 4)]:
        indices = np.rint(peaks[..., None] + offsets).astype(int).clip(1, bins // 2 - 1)
        neighborhood = magnitude[frames[:, None, None], indices]
        best = neighborhood.argmax(axis=-1, keepdims=True)
        peaks = np.take_along_axis(indices, best, axis=-1)[..., 0]
    left = magnitude[frames[:, None], peaks - 1]
    middle = magnitude[frames[:, None], peaks]
    right = magnitude[frames[:, None], peaks + 1]
    shift = (right - left) / np.maximum(2 * (2 * middle - left - right), 1e-8)
    measured = peaks + shift.clip(-0.5, 0.5)
    offsets = 12 * np.log2(measured / centers)
    valid = (middle > left) & (middle >= right) & (abs(offsets) <= 0.6)
    return offsets, np.where(valid, middle * centers, 0), measured * RATE / bins


def detuning(offsets, weight, width):
    # A neighboring string may dominate one partial. Downweight estimates that
    # disagree with the weighted median before averaging the remaining peaks.
    order = offsets.argsort(axis=1)
    sums = np.cumsum(np.take_along_axis(weight, order, axis=1), axis=1)
    rows = np.arange(len(order))
    median = offsets[rows, order[rows, (sums >= sums[:, -1:] / 2).argmax(axis=1)]]
    weight = weight * np.exp(-0.5 * ((offsets - median[:, None]) / width) ** 2)
    total = weight.sum(axis=1)
    return np.where(total > 1e-6, (weight * offsets).sum(axis=1) / np.maximum(total, 1e-6), np.nan)


def shared_peaks(hz, other):
    """Estimate how well each peak fits a partial of another ringing string."""
    fundamental = np.where(other > 0, 440 * 2 ** ((other - 69) / 12), np.inf)[:, None, :]
    multiple = np.rint(hz[:, :, None] / fundamental).clip(1, 24)
    gap = np.min(abs(hz[:, :, None] - multiple * fundamental), axis=2)
    return 1 / (1 + (gap / 24) ** 2)


def chord_peaks(offsets, weight, hz, target, frames, strings):
    # Start at the fretted pitches. Once we have a provisional tuning for
    # each string, a shared peak can move quite far at the upper partials.
    other = target[frames].copy()
    other[np.arange(len(other)), strings] = 0
    initial = detuning(offsets, weight * (1 - 0.75 * shared_peaks(hz, other)), 0.20)
    shift = np.zeros_like(target)
    shift[frames, strings] = np.nan_to_num(initial)
    tuned = np.where(other > 0, other + shift[frames], 0)
    return initial, weight * (1 - 0.9 * shared_peaks(hz, tuned))


def usual_tuning(target, initial, middle):
    """Use repeated stable observations from this recording as a soft prior."""
    tuning = np.full_like(target, np.nan)
    for s in range(6):
        use = middle[:, s] & (abs(initial[:, s]) < 0.4)
        if use.sum() < 60:
            continue
        tuning[:, s] = np.median(initial[use, s])
        for pitch in np.unique(target[use, s]):
            same = target[:, s] == pitch
            if (same & use).sum() >= 50:
                tuning[same, s] = np.median(initial[same & use, s])
    return tuning


def steady_frames(measured, adjusted, times, strings, first, last):
    """Reject isolated errors without flattening a moving pitch or bridging a gap."""
    steps = np.arange(-4, 5)
    local = measured[(times[:, None] + steps).clip(first[:, None], last[:, None]), strings[:, None]]
    speed = np.diff(local, axis=1)
    motion = ((np.ptp(local, axis=1) > 0.07) & (abs(speed).max(axis=1) < 0.22)
              & (abs(np.diff(speed, axis=1)).sum(axis=1) < 0.85 * abs(speed).sum(axis=1)))
    # The attack is noisy and the note gets quieter near the release.
    # Move the window inward at both edges, staying within the same pick.
    half = (last - first) // 2
    center = times.clip(first + np.minimum(half, 4), last - np.minimum(half, 2))
    window = adjusted[(center[:, None] + steps).clip(first[:, None], last[:, None]), strings[:, None]]
    median = np.median(window, axis=1)
    keep = motion | ~np.isfinite(median) | ~np.isfinite(local).all(axis=1)
    return np.where(keep, measured[times, strings], median)


def anchors(notes, frames):
    target = np.zeros((frames, 6))
    for note in notes:
        target[round(note.time * 100):round(note.end * 100), note.string - 1] = note.midi
    return target


def measure_strings(samples, target, dominant):
    """Keep chord peaks for the second pass without retaining the spectra."""
    initial = np.full_like(target, np.nan)
    size = 1280
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(samples, size // 2), size)[:-1:HOP]
    taper = np.hanning(size).astype(np.float32)
    overlaps = []
    for first in range(0, len(windows), 256):
        batch = windows[first:first + 256]
        local = target[first:first + len(batch)]
        t, s = np.nonzero(local)
        if not len(t):
            continue
        magnitude = np.abs(np.fft.rfft(batch * taper, axis=1, n=4096))
        offsets, weight, hz = partials(magnitude, t, local[t, s])
        solo = (local > 0).sum(axis=1)[t] == 1
        if (~solo).any():
            # Higher partials help on an isolated note but collide too often in chords.
            frames, strings = t[~solo], s[~solo]
            peaks = offsets[~solo, :6]
            coarse, distinct = chord_peaks(peaks, weight[~solo, :6], hz[~solo, :6], local, frames, strings)
            initial[first + frames, strings] = coarse
            overlaps.append((first + frames, strings, peaks, distinct))
        if not solo.any():
            continue
        t, s = t[solo], s[solo]
        estimate = detuning(offsets[solo], weight[solo], 0.12)
        # Use the continuous voice when it moves outside the harmonic search
        # radius. Independent estimates keep other strings out of pitch bends.
        voice = dominant[t + first]
        distance = abs(voice - local[t, s])
        moving = (distance <= 4) & ((distance > 0.5) | np.isnan(estimate))
        initial[t + first, s] = np.where(moving, voice - local[t, s], estimate)
    return initial, overlaps


def refine_chords(notes, target, initial, overlaps):
    """Resolve colliding partials and use the recording's tuning on steady notes."""
    result = initial.copy()
    first = np.zeros_like(target, dtype=int)
    last = np.zeros_like(first)
    for note in notes:
        start = round(note.time * 100)
        stop = min(len(target), round(note.end * 100))
        first[start:stop, note.string - 1] = start
        last[start:stop, note.string - 1] = stop - 1
    frames = np.arange(len(target))[:, None]
    tuning = usual_tuning(target, initial, (frames >= first + 3) & (frames <= last - 3))
    adjusted = initial.copy()
    change = np.zeros_like(target, dtype=bool)
    for t, s, peaks, weight in overlaps:
        raw = detuning(peaks, weight, 0.18)
        result[t, s] = raw
        prior = tuning[t, s, None]
        votes = np.where(np.isfinite(prior), weight / (1 + ((peaks - prior) / 0.15) ** 2), weight)
        adjusted[t, s] = detuning(peaks, votes, 0.18)
        support = (weight * (abs(peaks - raw[:, None]) < 0.07)).sum(axis=1)
        # Keep large deflections when the partials agree about them.
        change[t, s] = ~((abs(raw) > 0.35) & (support > 0.75 * weight.sum(axis=1)))
    t, s = np.nonzero(change)
    result[t, s] = steady_frames(result, adjusted, t, s, first[t, s], last[t, s])
    return result


def string_pitch(samples, notes, dominant):
    """Return fractional MIDI every 10 ms per string, with NaN for missing frames."""
    target = anchors(notes, len(dominant))
    initial, overlaps = measure_strings(samples, target, dominant)
    result = refine_chords(notes, target, initial, overlaps) if overlaps else initial
    result += target
    for note in notes:
        if guide := getattr(note, "guide", None):
            start = guide.start
            stop = min(round(note.end * 100), start + len(guide.values), len(result))
            if stop > start:
                result[start:stop, note.string - 1] = guide.values[:stop - start]
    return result
