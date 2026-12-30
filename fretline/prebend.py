"""Identify a note picked under tension and released onto a lower fret pitch."""

from dataclasses import dataclass

import numpy as np

from .fingering import OPEN


@dataclass(frozen=True)
class Release:
    leave: int
    land: int
    midi: int
    cents: int


def falling(pitch, level, frame, midi):
    voice = pitch[frame:frame + 220]
    if len(voice) < 22:
        return
    head = voice[1:9]
    head = head[np.isfinite(head)]
    if len(head) < 5:
        return
    start = np.median(head)
    if abs(start - midi) > .8:
        return
    moved = np.flatnonzero(voice[6:] < start - .36)
    if not len(moved):
        return
    mid = moved[0] + 6
    if mid < 8 or mid + 9 > len(voice):
        return
    # A prior rise would make this the second half of an ordinary bend.
    high = voice[2:mid]
    if not (np.ptp(high) < .72 and high.max() < start + .43):
        return
    rest = np.lib.stride_tricks.sliding_window_view(voice[mid:mid + 51], 8)
    steady = np.flatnonzero(np.ptp(rest, axis=1) < .21)
    if not len(steady):
        return
    land = mid + steady[0]
    if not np.isfinite(voice[mid:land]).all():
        return
    low = np.median(voice[land:land + 8])
    drop = start - low
    # The end of a slow release can sound nearly steady for another
    # 150 ms. Measure its height against the settled part of the tail.
    for offset in steady:
        if mid + offset > land + 15:
            break
        interval = rest[offset]
        settled = np.median(interval)
        if np.ptp(interval) < .075 and low - .45 < settled <= low + .06:
            low = settled
            break
    height = start - low
    anchor = round(low)
    if not (.68 <= height <= 3.75 and start > anchor + .50 and abs(low - anchor) < .40 and 41 <= anchor <= 86):
        return
    # Repeated dips in a wide vibrato can also settle near a lower fret.
    if np.any(voice[land:land + 18] > low + .45):
        return
    upper = np.flatnonzero(high > start - .13 * height)
    if not len(upper):
        return
    a = 2 + upper[-1]
    lower = np.flatnonzero(voice[a:land + 8] < start - .88 * drop)
    if not len(lower) or lower[0] < 6 or lower[0] > 45:
        return
    b = a + lower[0]
    # The falling edge should accelerate once. Two fret crossings can
    # take just as long, with a distinct second burst of speed.
    steps = -np.diff(voice[a - 1:b + 2])
    bursts = np.maximum(0, np.diff(steps, prepend=0)).sum()
    if not (steps.min() > -.08 and bursts < .235 * height and bursts - steps.max() < .05 * height):
        return
    sound = level[frame + a - 1:frame + b + 2]
    floor = .5 if b - a == 6 else .4
    if (sound.min() < .34 * sound.max() or sound[-2:].mean() < floor * sound[:2].mean()
            or sound[-2] < max(1e-5, .07 * level[frame:frame + b].max())):
        return
    return Release(int(frame + a), int(frame + land), anchor, round(100 * height))


def join(pitch, level, picks, slides):
    events = []
    releases = {}
    i = 0
    while i < len(picks):
        event = picks[i]
        frame, midi, string = event
        i += 1
        events.append(event)
        if frame in slides:
            continue
        move = falling(pitch, level, frame, midi)
        if not move:
            continue
        j = i
        while j < len(picks):
            t, key, _ = picks[j]
            if not (move.leave - 4 <= t <= move.land + 5 and move.midi <= key <= midi and t not in slides):
                break
            j += 1
        if j < len(picks) and picks[j][0] < move.land + 8:
            continue
        legal = np.flatnonzero((OPEN < move.midi) & (move.midi <= OPEN + 22)) + 1
        if string not in legal:
            target = picks[j - 1][2] if j > i else None
            string = int(target if target in legal else legal[np.argmin(abs(legal - (string or 3)))])
        events[-1] = (frame, move.midi, string)
        releases[frame] = move
        i = j
    return events, releases
