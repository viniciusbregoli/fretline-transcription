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


def overtones(magnitude, frames, midi):
    """Estimate detuning from the first six partials of each sounding note."""
    bins = (magnitude.shape[1] - 1) * 2
    centers = 440 * 2 ** ((midi - 69) / 12)[:, None] * np.arange(1, 7) * bins / RATE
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
    offsets = 12 * np.log2((peaks + shift.clip(-0.5, 0.5)) / centers)
    valid = (middle > left) & (middle >= right) & (abs(offsets) <= 0.6)
    weight = np.where(valid, middle * centers, 0)
    # A neighboring string may dominate one partial. Downweight estimates that
    # disagree with the weighted median before averaging the remaining peaks.
    order = offsets.argsort(axis=1)
    sums = np.cumsum(np.take_along_axis(weight, order, axis=1), axis=1)
    rows = np.arange(len(order))
    median = offsets[rows, order[rows, (sums >= sums[:, -1:] / 2).argmax(axis=1)]]
    weight *= np.exp(-0.5 * ((offsets - median[:, None]) / 0.12) ** 2)
    total = weight.sum(axis=1)
    return np.where(total > 1e-6, midi + (weight * offsets).sum(axis=1) / np.maximum(total, 1e-6), np.nan)


def anchors(notes, frames):
    target = np.zeros((frames, 6))
    for note in notes:
        target[round(note.time * 100):round(note.end * 100), note.string - 1] = note.midi
    return target


def string_pitch(samples, notes, dominant):
    """Return fractional MIDI every 10 ms per string, with NaN for missing frames."""
    target = anchors(notes, len(dominant))
    result = np.full_like(target, np.nan)
    size = 1280
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(samples, size // 2), size)[:-1:HOP]
    taper = np.hanning(size).astype(np.float32)
    for first in range(0, len(windows), 256):
        batch = windows[first:first + 256]
        local = target[first:first + len(batch)]
        t, s = np.nonzero(local)
        if not len(t):
            continue
        magnitude = np.abs(np.fft.rfft(batch * taper, axis=1, n=4096))
        estimate = overtones(magnitude, t, local[t, s])
        # Use the continuous voice when it moves outside the harmonic search
        # radius. Independent estimates keep other strings out of pitch bends.
        voice = dominant[t + first]
        distance = abs(voice - local[t, s])
        solo = (local > 0).sum(axis=1)[t] == 1
        moving = solo & (distance <= 4) & ((distance > 0.5) | np.isnan(estimate))
        result[t + first, s] = np.where(moving, voice, estimate)
    for note in notes:
        if guide := getattr(note, "guide", None):
            start = guide.start
            stop = min(round(note.end * 100), start + len(guide.values), len(result))
            if stop > start:
                result[start:stop, note.string - 1] = guide.values[:stop - start]
    return result
