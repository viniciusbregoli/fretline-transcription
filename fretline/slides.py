"""Find fret changes inside a pluck from the pitch track and the original waveform."""

from dataclasses import dataclass

import numpy as np

from .curves import HOP
from .fingering import OPEN
from .spectrum import RATE


@dataclass(frozen=True)
class Slide:
    leave: int
    land: int
    frets: int


def step_evidence(samples, pitch, a, b, midi, distance):
    """Resolve steps hidden by a 40 ms pitch window using 5 ms waveform comparisons."""
    center = np.arange((a - 1) * HOP, (b + 1) * HOP)
    guide = np.interp(center / HOP - a, np.arange(-1, b - a + 2), pitch[a - 1:b + 2])
    half = RATE / 880 * 2 ** ((69 - guide) / 12)

    def sample(t):
        index = t.astype(int)
        slope = samples[index + 1] - samples[index]
        return samples[index] + (t - index) * slope, slope

    def pairs(values):
        blocks = values.reshape(-1, HOP // 4).sum(axis=1)
        return blocks[1:] + blocks[:-1]

    left, u = sample(center - half)
    right, v = sample(center + half)
    error = left - right
    power = pairs(left ** 2 + right ** 2)
    residual = pairs(error ** 2) / np.maximum(power, power.mean() / 2 + 1e-12)
    # A new pick usually breaks periodicity. A bend can be just as fast
    # as a slide but has a much smaller change over a single 2.5 ms hop.
    if not .004 <= residual.max() < (.17 if abs(distance) == 1 else .38):
        return False
    derivative = (u + v) * half * (np.log(2) / 12)
    correction = -pairs(error * derivative) / np.maximum(pairs(derivative ** 2), 1e-9)
    fit = guide[HOP // 4::HOP // 4] + correction
    low, high = sorted((midi, midi + distance))
    jump = np.max(abs(np.diff(np.clip(fit[3:-3], low - .4, high + .4))))
    return jump >= .18 and (abs(distance) != 2 or jump < .72)


def crossings(samples, pitch, level):
    if len(pitch) < 12:
        return
    windows = np.lib.stride_tricks.sliding_window_view
    steady = np.ptp(windows(pitch, 4), axis=1) < .20
    # The landing has to last longer than a brief pause on an intermediate fret.
    targets = np.flatnonzero(windows(steady, 7).all(axis=1))
    for a in np.flatnonzero(steady[:-1] & ~steady[1:]) + 3:
        j = targets.searchsorted(a + 2)
        if j == len(targets):
            break
        b = targets[j]
        if a < 4 or b - a > 60:
            continue
        start = np.median(pitch[a - 3:a + 1])
        stop = np.median(pitch[b:b + 6])
        midi, goal = round(start), round(stop)
        distance = goal - midi
        if (not 1 <= abs(distance) <= 11 or abs(start - midi) > .4 or abs(stop - goal) > .4
                or abs(stop - start - distance) > .34 or not 2 * abs(distance) <= b - a <= 10 * abs(distance)):
            continue
        steps = np.diff(pitch[a:b + 1]) * np.sign(distance)
        if not (steps.min() > -.27 and .235 <= steps.max() < .86):
            continue
        # A two-fret jump in four frames is common on hammer-ons.
        if abs(distance) == 2 and b - a < 5:
            continue
        before = level[a - 2:a + 1].mean()
        after = level[b:b + 3].mean()
        if (before <= 1e-5 or not .16 < after / before < 1.45
                or level[a - 2:b + 3].min() < .14 * max(before, after)):
            continue
        if step_evidence(samples, pitch, a, b, midi, distance):
            yield int(a), int(b), midi, distance


def approaches_fret(pitch, frame, a, b, distance):
    # On a short slide the pitch often moves a few cents against the
    # direction of travel just before the finger crosses the fret.
    if abs(distance) > 2 or a - frame < 11:
        return True
    early = pitch[max(a - 16, frame + 2):a - 6]
    direction = np.sign(distance)
    shift = direction * (np.median(early) - np.median(pitch[a - 3:a]))
    interval = direction * (np.median(pitch[b:b + 6]) - np.median(pitch[a - 3:a + 1])) - abs(distance)
    if abs(distance) == 1:
        return shift > .014 and interval < .5 * shift
    return shift > -.01 and (shift > .008 or interval < .01 or b - a >= 6)


def join(samples, pitch, level, events):
    """Replace picks triggered by a slide with one playable start and destination."""
    picks = list(events)
    changes = {}
    pos, last = 0, -1
    for a, b, midi, distance in crossings(samples, pitch, level):
        if a <= last:
            continue
        low, high = sorted((midi, midi + distance))
        strings = np.flatnonzero((low > OPEN) & (high <= OPEN + 22)) + 1
        if not len(strings):
            continue
        while pos < len(picks) and picks[pos][0] < a - 2:
            pos += 1
        i = pos - 1
        if pos < len(picks) and picks[pos][0] <= a and picks[pos][1] == midi:
            i = pos
        if (i >= 0 and max(last + 1, a - 120) <= picks[i][0]
                and (picks[i][1] == midi or (a - picks[i][0] <= 9 and low <= picks[i][1] <= high))):
            frame, _, string = picks[i]
            end = i + 1
        else:
            # A wide slide can obscure the initial pick entirely. Recover
            # it only at a clear level rise from a quiet stretch.
            i = end = pos
            if abs(distance) == 1 and not (pos < len(picks) and picks[pos][0] <= b + 3
                                           and picks[pos][1] == midi + distance):
                continue
            near = level[max(0, a - 18):a + 1]
            frame = a - len(near) + 1 + int(np.argmax(near > .2 * near.max()))
            if frame < 3 or a - frame < 3 or level[frame - 3:frame].max() > .25 * near.max():
                continue
            if i and frame < picks[i - 1][0] + 6:
                continue
            string = None
        if (frame >= 4 and (not i or frame > picks[i - 1][0] + 6) and level[frame - 1] > .3 * level[frame]
                and level[frame - 4:frame - 1].max() < .2 * level[frame - 1]):
            frame -= 1
        if frame <= last or a - frame > 120 or not np.all(abs(pitch[frame + 2:a + 1] - midi) < .6):
            continue
        if not approaches_fret(pitch, frame, a, b, distance):
            continue
        # A smooth fall right at the pick can be the release of a pre-bent string.
        if distance < -1 and a - frame <= 4 and max(abs(np.diff(pitch[a:b + 1]))) < .35:
            continue
        while end < len(picks) and picks[end][0] <= b + 3 and low <= picks[end][1] <= high:
            end += 1
        if end < len(picks) and picks[end][0] < b + 6:
            continue
        if string not in strings:
            target = picks[end - 1][2] if i < end else None
            string = int(target if target in strings else strings[np.argmin(abs(strings - (string or 3)))])
        picks[i:end] = [(frame, midi, string)]
        changes[frame] = Slide(a, b, distance)
        pos, last = i + 1, b + 5
    return picks, changes
