"""Measure a guitar's strings from six isolated open notes or training recordings."""

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path

import numpy as np

from .audio import read_audio
from .benchmark import recordings
from .curves import melody
from .fingering import OPEN
from .inharmonicity import measure
from .spectrum import HOP, RATE, resample


@dataclass(frozen=True)
class Profile:
    stretch: tuple[float, ...]
    training_players: tuple[str, ...] = ()

    def __post_init__(self):
        if len(self.stretch) != 6 or not all(0 < value < 100 for value in self.stretch):
            raise ValueError("Expected six positive string coefficients")

    @classmethod
    def load(cls, path):
        data = json.loads(path.read_text())
        return cls(tuple(data["stretch"]), tuple(data["training_players"]))


def estimate(strings, measurements, players=(), *, fundamental=None):
    slope, agreement = measurements.T
    result = []
    for string in range(1, 7):
        valid = (strings == string) & (slope > 0) & (agreement >= 0.35)
        if fundamental is not None and (valid & fundamental).sum() >= 3:
            valid &= fundamental
        values = slope[valid]
        if len(values) < 3:
            raise ValueError(f"Could not measure string {string}. Play it alone and let it ring.")
        result.append(float(np.median(values)))
    return Profile(tuple(result), tuple(sorted(players)))


def calibrate(samples, rate):
    """Use only steady windows at the six open pitches in standard tuning."""
    mono = resample(samples, rate)
    pitch = melody(mono, [])
    frames, strings, fundamental = [], [], []
    for frame in range(0, len(pitch) - 12, 2):
        # Some pickups emphasize the second partial. Fall back to its octave
        # only when too few windows agree at the open pitch itself.
        delta = pitch[frame + 2:frame + 11, None] - OPEN
        matches = np.flatnonzero((np.minimum(abs(delta), abs(delta - 12)) < 0.45).all(axis=0))
        if len(matches):
            frames.append(frame // 2)
            strings.append(matches[0] + 1)
            fundamental.append((abs(delta[:, matches[0]]) < 0.45).all())
    strings = np.asarray(strings, dtype=int)
    values = measure(mono, np.asarray(frames, dtype=int), OPEN[strings - 1])
    return estimate(strings, values, fundamental=np.asarray(fundamental, dtype=bool))


def guitarset(root, players):
    """Fit on annotated solos by the training players, using microphone audio."""
    strings, measurements = [], []
    for _, samples, rate, notes in recordings(root, players):
        mono = resample(samples, rate)
        frames = np.array([round(note.time * RATE / HOP) for note in notes], dtype=int)
        pitches = np.array([note.midi for note in notes])
        measurements.append(measure(mono, frames, pitches))
        strings.extend(note.string for note in notes)
    if not strings:
        raise ValueError("No calibration notes found")
    return estimate(np.array(strings), np.vstack(measurements), players)


def main():
    from .neural_benchmark import TRAIN_PLAYERS

    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("wav", nargs="?", type=Path, help="WAV with six isolated open strings")
    source.add_argument("--guitarset", action="store_true")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--exclude", choices=sorted(TRAIN_PLAYERS), help="Omit one training player")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.guitarset:
        profile = guitarset(args.data, TRAIN_PLAYERS - {args.exclude})
    else:
        if args.exclude:
            parser.error("--exclude requires --guitarset")
        profile = calibrate(*read_audio(str(args.wav)))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x") as output:
        print(json.dumps(asdict(profile), indent=2, allow_nan=False), file=output)


if __name__ == "__main__":
    main()
