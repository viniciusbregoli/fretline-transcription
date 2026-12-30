"""Follow one guitar voice through bends, releases and low-amplitude vibrato."""

from dataclasses import dataclass, replace

import numpy as np

from .audio import continues_note
from .curves import HOP
from .fingering import OPEN
from .polyphony import TimedNote, analyze, fingering
from .spectrum import RATE


@dataclass(frozen=True)
class LeadNote(TimedNote):
    curve: tuple[float | None, ...]
    bend: int
    vibrato: float
    depth: int


def attacks(notes, pitch, level):
    """Resolve simultaneous detections and fill clear plucks missed by the network."""
    events = []
    i = 0
    while i < len(notes):
        start = round(notes[i].time * 100)
        stop = i + 1
        while stop < len(notes) and round(notes[stop].time * 100) < start + 4:
            stop += 1
        early = pitch[start + 2:start + 8]
        voiced = early[np.isfinite(early)]
        if len(voiced) and stop > i + 1:
            i = min(range(i, stop), key=lambda j: np.median(abs(voiced - notes[j].midi)))
        note = notes[i]
        events.append((round(note.time * 100), note.midi, note.string))
        i = stop

    # Demand both a step up in level and a stable pitch. Otherwise finger noise
    # between notes and overtones emerging in the decay look like new picks.
    envelope = np.pad(level, (8, 6))
    mean = np.lib.stride_tricks.sliding_window_view(envelope, 6).mean(axis=1)
    before, after = mean[:len(level)], mean[8:8 + len(level)]
    peaks = np.where(after >= max(1e-5, level.max() * 0.025), after - 4 * before, 0)
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(peaks, 8), 17)
    starts = np.array([n[0] for n in events])
    for t in np.flatnonzero((peaks > 0) & (peaks == windows.max(axis=1))):
        if np.any(abs(starts - t) < 10):
            continue
        early = pitch[t + 1:t + 10]
        voiced = early[np.isfinite(early)]
        if len(voiced) < 7:
            continue
        center = np.median(voiced)
        midi = round(center)
        if 40 <= midi <= 86 and np.percentile(abs(voiced - center), 80) <= 0.32:
            events.append((int(t), midi, None))
    return sorted(events)


def trace(pitch, level, midi, string):
    """Track to the next pick or loss of periodicity, bridging short dropouts."""
    early = pitch[:10]
    voiced = np.flatnonzero(abs(early - midi) < 1.65)
    if len(voiced) < 2:
        return None
    first = last = voiced[0]
    start = np.median(early[voiced[:4]])
    late = pitch[6:12]
    late = late[np.isfinite(late)]
    if (string and midi > OPEN[string - 1] and 0.65 < midi - start < 1.45
            and len(late) and np.median(late) > start + 0.45):
        midi -= 1
    peak = level[:10].max()
    curve = np.full(len(pitch), np.nan)
    curve[first] = pitch[first]
    highest = curve[first]
    for j in range(first + 1, len(pitch)):
        gap = j - last
        if gap > 6:
            break
        point = pitch[j]
        if not np.isfinite(point) or level[j] < peak * 0.004:
            continue
        # During decay the second harmonic can outlive the fundamental.
        if abs(point - 12 - curve[last]) < 0.27 and level[j] < peak * 0.6:
            point -= 12
        # Let a stretched string snap back faster than it rose. Only relax
        # continuity on the way down to the picked pitch after a wide bend.
        returning = highest >= midi + 1.3 and midi - 0.25 <= point < curve[last] and curve[last] >= midi + 0.5
        limit = (0.65 if returning else 0.35) + 0.105 * gap
        if abs(point - midi) > 4 or abs(point - curve[last]) > limit:
            continue
        peak = max(peak, level[j])
        highest = max(highest, point)
        if gap > 1:
            curve[last + 1:j] = np.linspace(curve[last], point, gap + 1)[1:-1]
        curve[j] = point
        last = j
    if last - first < (4 if string else 10):
        return None
    values = curve[first:last + 1]
    values[:] = np.convolve(np.pad(values, 1, mode="edge"), [0.25, 0.5, 0.25], "valid")
    return midi, curve[:last + 1]


def correlation(values, lag):
    a, b = values[lag:], values[:-lag]
    return 2 * (a @ b) / max(1e-9, a @ a + b @ b)


def oscillation(window, stride):
    """Check for recurring cycles on a drifting pitch baseline."""
    size = len(window)
    t = np.arange(size) - (size - 1) / 2
    centered = window - window.mean() - t * (window @ t) / (t @ t)
    x = centered - np.convolve(np.pad(centered, 11, mode="edge"), np.ones(23) / 23, "valid")
    taper = np.hanning(size)
    spectrum = abs(np.fft.rfft(x * taper, n=512))
    spectrum[:11] = 0
    peak = spectrum.argmax()
    slow = stride > 1
    frequency = peak * 100 / 512
    if not (2.85 <= frequency <= 9 and frequency * size >= (210 if slow else 245)):
        return None
    amplitude = 2 * spectrum[peak] / taper.sum()
    power = (taper @ (x * x)) / taper.sum()
    coherence = amplitude ** 2 / max(1e-9, 2 * power)
    # A bend can also have a strong spectral peak. Check that it actually
    # comes back to the same phase and reverses after half a cycle.
    if (amplitude < (3 if slow else 4.5) or coherence < 0.6
            or correlation(x, round(100 / frequency)) < (0.55 if slow else 0.58)
            or correlation(x, round(50 / frequency)) > (-0.5 if slow else -0.56)):
        return None
    left, center, right = spectrum[peak - 1:peak + 2]
    shift = 0.5 * (right - left) / max(1e-9, 2 * center - left - right)
    # Measure depth on the original contour. Removing slow drift for the
    # periodicity test changes the amplitude of a sinusoid.
    cycles = (peak + shift) / 512
    projection = (centered * taper) @ np.exp(-2j * np.pi * t * cycles)
    depth = 2 * abs(projection) / taper.sum()
    return amplitude * coherence, cycles * 100 / stride, depth


def vibrato(cents, strong):
    # The same test at three time scales covers fast vibrato and very slow
    # repeated changes. Check the faster motion first on bent notes.
    for stride in (1, 3, 4):
        count = len(cents) // stride
        size = min(88 if stride == 1 else 65, count)
        if size < 36:
            continue
        averaged = cents[:count * stride].reshape(count, stride).mean(axis=1)
        last = count - size
        cycles = []
        for i in sorted(set(range(0, last + 1, 20)) | {last}):
            if strong[i * stride:(i + size) * stride].mean() < 0.52:
                continue
            result = oscillation(averaged[i:i + size], stride)
            if result:
                cycles.append(result)
        if cycles:
            _, hz, depth = max(cycles)
            if stride > 1 or len(cycles) >= 2 or depth >= 8:
                return round(float(hz), 1), round(depth)
    return 0, 0


def expression(curve, midi, level):
    first = np.flatnonzero(np.isfinite(curve))[0]
    cents = (curve[first:] - midi) * 100
    level = level[first:]
    # Keep the audible tail for playback but ignore weak frames for labels.
    strong = level > level.max() * 0.02
    start = np.median(cents[:4])
    bend = 0
    if len(cents) >= 24 and strong.sum() >= 16 and abs(start) < 60:
        rise = np.percentile(cents[strong], 95) - start
        # Muting can pull the last few pitch estimates sharply upward.
        # Require an audible transition and a sustained top.
        delta = cents - start
        rising = strong & (delta > 0.22 * rise) & (delta < 0.82 * rise)
        high = strong & (delta > 0.7 * rise)
        if (75 <= rise <= 375 and rising.sum() >= 3
                and np.convolve(high, np.ones(10), "valid").max() >= 6):
            bend = round(rise)
    hz, depth = vibrato(cents[2:-1], strong[2:-1])
    return bend, hz, depth


def continuous_cycles(samples, pitch, start):
    """Compare samples one local period apart throughout the possible pick."""
    if start < 5 or (start + 5) * HOP > len(samples) or start + 5 > len(pitch):
        return False
    signal = samples[(start - 5) * HOP:(start + 5) * HOP]
    center = np.arange(HOP, 9 * HOP)
    curve = np.interp(center / HOP, np.arange(1, 10), pitch[start - 4:start + 5])
    half = RATE / 880 * 2 ** ((69 - curve) / 12)
    if not np.all(half < HOP):
        return False
    axis = np.arange(len(signal))
    left = np.interp(center - half, axis, signal)
    right = np.interp(center + half, axis, signal)

    # A hammer-on can keep most of its energy. Check every 20 ms window
    # separately so a short break in the waveform cannot hide in the sustain.
    def energy(values):
        blocks = (values ** 2).reshape(-1, HOP).sum(axis=1)
        return blocks[1:] + blocks[:-1]

    return bool(np.all(energy(left - right) < .02 * (energy(left) + energy(right))))


def rising_bend(samples, pitch, level, previous, start, midi):
    """Check whether a higher attack falls inside an uninterrupted rise."""
    first, anchor, string = previous
    stop = start + 6
    if not 0 < midi - anchor <= 4 or start - first < 10 or stop > len(pitch):
        return False
    window = pitch[start - 10:stop]
    delta = np.diff(window)
    rise = window[-1] - window[0]
    # The pitch window blurs a fret change across several frames. Count
    # each acceleration to distinguish a series of fret changes from one rise.
    bursts = np.maximum(0, np.diff(delta, prepend=0)).sum()
    if not (rise > 0.45 and delta.min() > -0.10 and delta.max() < 0.40 and bursts < rise / 5):
        return False
    if not continuous_cycles(samples, pitch, start):
        return False
    # A locally smooth rise may have started after a gap or on a different
    # pitch. Require the original pick to reach all the way through it.
    measured = trace(pitch[first:stop], level[first:stop], anchor, string)
    return measured is not None and len(measured[1]) == stop - first


def track(samples, notes, pitch):
    if not len(pitch):
        return []
    blocks = np.pad(samples, (0, -len(samples) % HOP)).reshape(-1, HOP)
    level = np.sqrt(np.mean(blocks ** 2, axis=1))
    events = []
    for start, midi, string in attacks(notes, pitch, level):
        if events and rising_bend(samples, pitch, level, events[-1], start, midi):
            continue
        # A bend returning to its original pitch can trigger the attack head
        # again. Only merge if a moving, periodic waveform spans the pick.
        if events and midi == events[-1][1] and start - events[-1][0] >= 10:
            window = pitch[start - 10:start + 6]
            if (np.ptp(window) >= 0.25 and np.max(abs(np.diff(window))) < 0.25
                    and continues_note(samples, RATE, start * HOP, midi)):
                continue
        events.append((start, midi, string))
    result = []
    for i, (start, midi, string) in enumerate(events):
        stop = events[i + 1][0] if i + 1 < len(events) else len(pitch)
        measured = trace(pitch[start:stop], level[start:stop], midi, string)
        if measured is None:
            continue
        midi, curve = measured
        end = min(len(samples) / RATE, (start + len(curve)) / 100)
        bend, vibrato, depth = expression(curve, midi, level[start:start + len(curve)])
        values = tuple(round(float(m), 3) if np.isfinite(m) else None for m in curve)
        result.append(LeadNote(start / 100, midi, string or 0, end, values, bend, vibrato, depth))

    # Let the estimated hand position choose strings for recovered plucks.
    # Keep the network and calibration choices on existing attacks.
    if any(not n.string for n in result):
        frames = np.array([round(n.time * 100) for n in result])
        pitches = np.array([n.midi for n in result])
        fixed = np.array([n.string for n in result])[:, None] == np.arange(1, 7)
        strings = fingering(frames, pitches, np.ones(len(result)), fixed, weight=100)
        result = [n if n.string else replace(n, string=int(s)) for n, s in zip(result, strings)]
    return result


def transcribe(samples, rate, model, *, profile=None):
    notes, mono, pitch = analyze(samples, rate, model, profile=profile)
    return track(mono, notes, pitch)


def contours(notes):
    """Expand the individual lead curves into per-string rows for CSV export."""
    length = max((round(n.time * 100) + len(n.curve) for n in notes), default=0)
    curves = np.full((length, 6), np.nan)
    for n in notes:
        start = round(n.time * 100)
        curves[start:start + len(n.curve), n.string - 1] = n.curve
    return curves
