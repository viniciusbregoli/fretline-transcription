"""Choose strings for a phrase with a Viterbi search over fretting-hand positions."""

from dataclasses import dataclass

import numpy as np

OPEN = np.array([64, 59, 55, 50, 45, 40])
ACOUSTIC_WEIGHT = 2.0
HANDS = np.arange(1, 20)  # First fret of a four-fret span on a 22-fret neck.
MOVE = np.abs(HANDS[:, None] - HANDS)


@dataclass(frozen=True)
class Note:
    time: float
    midi: int
    string: int

    @property
    def fret(self):
        return self.midi - int(OPEN[self.string - 1])


def position_costs(pitches):
    """Cost of each string at each hand position, in frets of hand movement."""
    fret = np.asarray(pitches)[:, None, None] - OPEN
    hand = HANDS[:, None]
    stretch = np.maximum(hand - fret, fret - (hand + 3))
    # A stray detected pitch should cost less than moving the whole hand far away.
    return np.select(
        [(fret < 0) | (fret > 22), fret == 0, stretch <= 0, stretch == 1],
        [np.inf, 1.5, 0.0, 1.0],
        default=2.5 + 0.01 * np.abs(hand - fret),
    )


def assign_frets(events, scores, acoustic_weight=ACOUSTIC_WEIGHT):
    """Combine one row of six ridge scores per (time, MIDI) event with movement costs."""
    if not np.isfinite(acoustic_weight) or acoustic_weight < 0:
        raise ValueError("Acoustic weight must be finite and nonnegative")
    if not events:
        return []
    if scores.shape != (len(events), 6):
        raise ValueError("Expected six string scores per note")
    costs = position_costs([midi for _, midi in events])
    if not np.isfinite(costs[:, 0, :]).any(axis=1).all():
        raise ValueError("Pitch outside the fretboard")
    costs -= acoustic_weight * scores[:, None, :]
    strings = costs.argmin(axis=2) + 1
    # A small preference for low positions resolves otherwise ambiguous phrases.
    local = costs.min(axis=2) + 0.01 * HANDS
    best = local[0]
    back = []
    for row in local[1:]:
        transitions = best + MOVE
        back.append(transitions.argmin(axis=1))
        best = transitions.min(axis=1) + row

    hand = best.argmin()
    notes = []
    for i in reversed(range(len(events))):
        time, midi = events[i]
        notes.append(Note(time, midi, int(strings[i, hand])))
        if i:
            hand = back[i - 1][hand]
    return notes[::-1]
