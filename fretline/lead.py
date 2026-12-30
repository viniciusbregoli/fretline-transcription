"""Follow one guitar voice through bends, releases, slides and vibrato."""

from dataclasses import dataclass, replace

import numpy as np

from . import prebend, slides
from .audio import continues_note
from .bend_strings import check_strings
from .curves import HOP
from .fingering import OPEN
from .polyphony import TimedNote, analyze, fingering
from .spectrum import RATE

TAPER = np.hanning(2 * HOP)


@dataclass(frozen=True)
class LeadNote(TimedNote):
    curve: tuple[float | None, ...]
    bend: int
    vibrato: float
    depth: int
    slide: int = 0
    prebend: int = 0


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
        # A three-semitone bend in 80 ms can exceed the usual jump limit.
        # Require motion on both sides of the jump, even near the attack.
        if (gap == 1 and j >= 2 and j + 1 < len(pitch)
                and curve[last] - curve[last - 1] > .12 and pitch[j + 1] - point > .12):
            limit = .75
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


def cycle_energy(samples, frame, pitch):
    """Measure the residual one local period apart, in 10 ms blocks."""
    if frame < 1 or (frame + len(pitch)) * HOP > len(samples):
        return None
    signal = samples[(frame - 1) * HOP:(frame + len(pitch)) * HOP]
    center = np.arange(HOP, len(pitch) * HOP)
    curve = np.interp(center / HOP, np.arange(1, len(pitch) + 1), pitch)
    half = RATE / 880 * 2 ** ((69 - curve) / 12)
    if not np.all(half < HOP):
        return None
    axis = np.arange(len(signal))
    left = np.interp(center - half, axis, signal)
    right = np.interp(center + half, axis, signal)

    def energy(values):
        return (values ** 2).reshape(-1, HOP).sum(axis=1)

    return energy(left - right), energy(left) + energy(right)


def continuous_cycles(samples, pitch, start):
    """Check each 20 ms window so a brief hammer-on cannot hide in the sustain."""
    if start < 5 or start + 5 > len(pitch):
        return False
    energy = cycle_energy(samples, start - 4, pitch[start - 4:start + 5])
    if energy is None:
        return False
    error, power = energy
    return bool(np.all(error[1:] + error[:-1] < .02 * (power[1:] + power[:-1])))


def quick_bend(samples, pitch, frame, curve, level, midi, string, bend=0):
    """Check a rise near the attack, including notes too short for a long hold."""
    first = np.flatnonzero(np.isfinite(curve))[0]
    v = curve[first:]
    level = level[first:]
    unchanged = midi, bend, None
    rejected = midi, 0, None
    if len(v) < 11 or (not bend and len(v) > 40):
        return unchanged
    strong = level > level.max() * .02
    if strong.sum() < 9:
        return unchanged
    base = np.median(v[:3])
    height = np.percentile(v[strong], 95) - base
    if not .68 <= height <= 3.75:
        return unchanged
    begin = np.flatnonzero(strong & (v > base + .14 * height))[0]
    top = np.flatnonzero(strong & (v > base + .82 * height))[0]
    if top > 22:
        return unchanged
    if top < 5 or top - begin < 4 or np.sum(strong & (v > base + .72 * height)) < 3:
        return rejected
    steps = np.diff(v[max(0, begin - 1):top + 1])
    if steps.min() < -.10 or steps.max() > .28 * height:
        return rejected
    # A gap bridged for playback is not evidence of a continuous rise.
    raw = pitch[frame + first:frame + first + top + 1]
    observed = abs(raw - v[:top + 1]) < .25
    if not (observed[1:] | observed[:-1]).all():
        return rejected

    # A step to a new fret can look smooth through a 40 ms pitch window.
    # Require closer agreement with the waveform for steeper rises.
    left = max(2, begin - 1)
    energy = cycle_energy(samples, frame + first + left, v[left:top + 2])
    if energy is None:
        return rejected
    error, power = energy
    residual = error / np.maximum(power, 1e-6)
    peak, mean = (.02, .008) if steps.max() > .225 else (.06, .03)
    if residual.max() > peak or residual.mean() > mean:
        return rejected

    # By the time the network recognizes the pick, its pitch may have
    # crossed into the next semitone. Keep the measured curve in place.
    low = .5 * (v[:4] + v[1:5]).min()
    anchor = midi
    if midi > 40 and (not string or midi > OPEN[string - 1]) and .45 < midi - low < 1.45:
        anchor -= 1
    if abs(base - anchor) > .62:
        return unchanged
    return anchor, bend if bend and anchor == midi else round(height * 100), frame + first + top


def refine_motion(samples, frame, values, midi, threshold):
    """Adjust moving frames in place without smoothing across a turning point."""
    centers = np.arange(2, len(values) - 2)
    moving = abs(values[centers, None] - values[centers[:, None] + [-2, -1, 1, 2]]).max(axis=1) > threshold
    centers = centers[moving]
    if not len(centers):
        return

    # One Gauss-Newton step per frame. The two samples are half a period
    # either side of the center. A pitch change moves them in opposite directions.
    offsets = centers[:, None] * HOP + np.arange(-HOP, HOP)
    pitch = np.interp(offsets / HOP, np.arange(len(values)), values)
    half = RATE / 880 * 2 ** ((69 - pitch) / 12)
    times = frame * HOP + offsets

    def sample(t):
        index = t.astype(int)
        slope = samples[index + 1] - samples[index]
        return samples[index] + (t - index) * slope, slope

    left, a = sample(times - half)
    right, b = sample(times + half)
    error = left - right
    derivative = (a + b) * half * (np.log(2) / 12)
    change = -(TAPER * error * derivative).sum(axis=1) / np.maximum(1e-9, (TAPER * derivative ** 2).sum(axis=1))
    clear = (TAPER * error ** 2).sum(axis=1) < .018 * (TAPER * (left ** 2 + right ** 2)).sum(axis=1)
    keep = clear & (abs(change) < .3) & (abs(values[centers] + change - midi) <= 4)
    values[centers[keep]] += change[keep]


def refine_bend(samples, frame, curve, level, midi, bend):
    first = np.flatnonzero(np.isfinite(curve))[0]
    values = curve[first:first + 40]
    refine_motion(samples, frame + first, values, midi, .10)

    # A short release may turn around too quickly for a sustained top.
    # Keep the percentile estimate for a held bend or a weak tail.
    strong = level[first:first + len(values)] > level.max() * .08
    peak = np.argmax(np.where(strong[:-2], values[:-2], -np.inf))
    if np.any(strong[peak:] & (values[peak:] < values[peak] - .35)):
        height = round(100 * (values[peak] - np.median(values[:3])))
        if 68 <= height <= 375 and abs(height - bend) < 35:
            return height
    return bend


def pulse_pair(x, level, floor):
    """Find two peaks with a trough between them and motion on both sides."""
    peaks = np.flatnonzero((x[1:-1] > x[:-2]) & (x[1:-1] >= x[2:])) + 1
    for j, a in enumerate(peaks):
        if a < 2 or level[a] < floor:
            continue
        for b in peaks[j + 1:]:
            period = b - a
            if period > 33:
                break
            if period < 11:
                continue
            middle = a + 1 + x[a + 1:b].argmin()
            left, right = x[a] - x[middle], x[b] - x[middle]
            swing = left + right
            if min(left, right) < .12 or max(left, right) > 1.3 or swing < .31:
                continue
            if min(middle - a, b - middle) < .3 * period or level[a:b + 1].min() < floor:
                continue
            margin = int(.75 * period + .5)
            start = max(0, a - margin)
            i = start + x[start:a].argmin()
            stop = b + 1 + x[b + 1:b + margin + 1].argmin()
            side = min(x[a] - x[i], x[b] - x[stop])
            if min(a - i, stop - b) < .15 * period or side < max(.04, .1 * swing):
                continue
            # A trill spends most of each half-cycle on a fret. The squared
            # mean speed divided by mean square speed measures how much of
            # the interval carries the motion. A constant speed scores one.
            if all((x[u] - x[v]) ** 2 >= .6 * (v - u) * np.sum(np.diff(x[u:v + 1]) ** 2)
                   for u, v in ((a, middle), (middle, b))):
                yield side + swing, a, middle, b, margin


def short_vibrato(samples, frame, curve, level, midi, *, refine):
    first = np.flatnonzero(np.isfinite(curve))[0]
    values = curve[first:]
    if len(values) < 19 or np.ptp(values) < .15:
        return 0, 0
    floor = level.max() * .08
    # A short note can start at either end of the oscillation.
    pairs = [pair for x in (values, -values) for pair in pulse_pair(x, level[first:], floor)]
    for _, a, middle, b, margin in sorted(pairs, reverse=True):
        energy = cycle_energy(samples, frame + first + a, values[a:b + 1])
        if energy is None:
            continue
        error, power = energy
        if np.any(error >= .02 * power):
            continue

        def peak(t):
            left, center, right = values[t - 1:t + 2]
            return t + .5 * (right - left) / (2 * center - left - right)

        hz = 100 / (peak(b) - peak(a))
        if refine:
            start = max(0, a - margin)
            refine_motion(samples, frame + first + start, values[start:b + margin + 1], midi, .035)
        depth = 25 * abs(values[a] + values[b] - 2 * values[middle])
        return round(float(hz), 1), round(depth)
    return 0, 0


def bend_attacks(samples, pitch, level, picks):
    """Recover isolated attacks whose pitch starts moving before it settles."""
    padded = np.pad(level, (2, 1))
    contrast = .6 * level + .4 * padded[3:] - .875 * (padded[:-3] + padded[1:-2])
    peaks = np.where(contrast >= max(1e-5, .035 * level.max()), contrast, 0)
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(peaks, 5), 11)
    picks = list(picks)
    i = 0
    for t in np.flatnonzero((peaks > 0) & (peaks == windows.max(axis=1))):
        while i < len(picks) and picks[i][0] < t - 4:
            i += 1
        if (i and picks[i - 1][0] > t - 9) or t + 11 > len(pitch):
            continue
        early = pitch[t + 1:t + 5]
        voiced = early[np.isfinite(early)]
        if len(voiced) < 3:
            continue
        center = float(np.median(voiced))
        midi = round(center)
        if not 40 <= midi <= 86 or not np.any(pitch[t + 5:t + 23] > center + .55):
            continue
        measured = trace(pitch[t:t + 35], level[t:t + 35], midi, None)
        if not measured:
            continue
        _, curve = measured
        anchor, _, top = quick_bend(samples, pitch, t, curve, level[t:t + len(curve)], midi, None)
        if top is None:
            continue

        # The network can fire on the destination pitch alone, or on both
        # ends of the bend. Never remove a pick across a break in the signal.
        current = picks[i] if i < len(picks) and picks[i][0] <= t + 4 else None
        if current and not 0 <= current[1] - anchor <= 4:
            continue
        j = i + int(current is not None)
        while j < len(picks) and picks[j][0] <= top + 2:
            frame, target, _ = picks[j]
            if not 0 < target - anchor <= 4 or not continuous_cycles(samples, pitch, frame):
                break
            j += 1
        if current and current[1] - anchor <= 1 and j == i + 1:
            continue
        if j == i and j < len(picks) and picks[j][0] < t + 11:
            continue
        frame = current[0] if current and abs(current[0] - t) <= 2 else int(t)
        string = picks[i][2] if j > i else None
        if string and anchor < OPEN[string - 1]:
            string = None
        picks[i:j] = [(frame, anchor, string)]
    return picks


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


def track(samples, notes, pitch, *, profile=None, examples=None):
    if not len(pitch):
        return []
    blocks = np.pad(samples, (0, -len(samples) % HOP)).reshape(-1, HOP)
    level = np.sqrt(np.mean(blocks ** 2, axis=1))
    events = []
    picks = attacks(notes, pitch, level)
    for start, midi, string in bend_attacks(samples, pitch, level, picks):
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
    events, changes = slides.join(samples, pitch, level, events)
    events, releases = prebend.join(pitch, level, events, changes)
    result = []
    for i, (start, midi, string) in enumerate(events):
        stop = events[i + 1][0] if i + 1 < len(events) else len(pitch)
        if start in changes or start in releases:
            move = changes.get(start) or releases[start]
            slide = changes[start].frets if start in changes else 0
            raised = releases[start].cents if start in releases else 0
            target = midi + slide
            tail = trace(pitch[move.land:stop], level[move.land:stop], target, string)
            # Keep the arrival even if its volume drops too quickly to track a tail.
            held = tail[1] if tail else pitch[move.land:move.land + 6]
            before = pitch[start:move.land].astype(float)
            onset = before[:move.leave - start]
            onset[abs(onset - (midi + raised / 100)) > .6] = np.nan
            contour = np.r_[before, held]
            values = tuple(round(float(m), 3) if np.isfinite(m) else None for m in contour)
            end = min(len(samples) / RATE, (start + len(values)) / 100)
            _, rate, depth = expression(held, target, level[move.land:move.land + len(held)])
            result.append(LeadNote(start / 100, midi, string, end, values, 0, rate, depth, slide, raised))
            continue
        measured = trace(pitch[start:stop], level[start:stop], midi, string)
        if measured is None:
            continue
        midi, curve = measured
        end = min(len(samples) / RATE, (start + len(curve)) / 100)
        envelope = level[start:start + len(curve)]
        bend, vibrato, depth = expression(curve, midi, envelope)
        midi, bend, top = quick_bend(samples, pitch, start, curve, envelope, midi, string, bend)
        if not vibrato:
            vibrato, depth = short_vibrato(samples, start, curve, envelope, midi, refine=top is None)
        if top is not None:
            bend = refine_bend(samples, start, curve, envelope, midi, bend)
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
    return check_strings(samples, result, profile, examples)


def transcribe(samples, rate, model, *, profile=None):
    notes, mono, pitch = analyze(samples, rate, model, profile=profile)
    return track(mono, notes, pitch, profile=profile, examples=getattr(model, "string_profiles", None))


def contours(notes):
    """Expand the individual lead curves into per-string rows for CSV export."""
    length = max((round(n.time * 100) + len(n.curve) for n in notes), default=0)
    curves = np.full((length, 6), np.nan)
    for n in notes:
        start = round(n.time * 100)
        curves[start:start + len(n.curve), n.string - 1] = n.curve
    return curves
