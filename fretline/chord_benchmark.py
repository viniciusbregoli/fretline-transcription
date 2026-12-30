"""Measure pitch tracking with known picks, independently of onset and fret detection."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from .curves import HOP, melody, string_pitch
from .double_stop_benchmark import Pick, recorded_examples
from .expression_benchmark import EXERCISES, pluck
from .fingering import OPEN
from .network import load_model
from .polyphony import TimedNote

# High E first. Keep the moving string fretted on every voicing.
SHAPES = ((1, 1, 2, 3, 3, 1), (3, 4, 5, 5, 3), (5, 5, 6, 7, 7, 5),
          (5, 6, 5, 7), (7, 8, 9, 9, 7), (10, 10, 11, 12), (12, 12, 12, 14, 14, 12))
GESTURES = (EXERCISES[0], EXERCISES[3], EXERCISES[4], ("medium", 0, 5, 20, False),
            ("fast", 0, 8, 27, False), ("rise", 35, 0, 0, True))


def examples(count, seed):
    rng = np.random.default_rng(seed)
    for shape in SHAPES:
        for gesture in GESTURES:
            for take in range(4):
                strings = rng.choice(len(shape), count, replace=False)
                picks, signals, reference = [], [], []
                for i, s in enumerate(strings):
                    midi = int(OPEN[s] + shape[s])
                    # Treat each mixture as a separate recording with its own tuning.
                    tuned = midi + rng.uniform(-.2, .2)
                    exercise = GESTURES[0] if i else gesture
                    x, pitch = pluck(tuned, exercise, take % 2 == 1, rng)
                    delay = 0 if take == 0 else int(rng.integers(0, 33))
                    signals.append(np.pad(x, (delay * HOP, 0))[:len(x)] * rng.uniform(.6, 1.4))
                    picks.append(Pick(.2 + delay / 100, midi, int(s) + 1))
                    reference.append(pitch[:len(pitch) - delay])
                samples = np.sum(signals, axis=0)
                yield gesture[0], samples * .8 / max(abs(samples)), picks, reference


def evaluate(cases):
    result = {}
    for name, samples, picks, reference in cases:
        notes = [TimedNote(pick.time, pick.midi, pick.string, pick.time + len(pitch) / 100)
                 for pick, pitch in zip(picks, reference, strict=True)]
        notes.sort(key=lambda n: (n.time, n.string))
        measured = string_pitch(samples, notes, melody(samples, notes))
        for i, (pick, pitch) in enumerate(zip(picks, reference, strict=True)):
            start = round(pick.time * 100)
            curve = measured[start:start + len(pitch), pick.string - 1]
            # As in the double stop comparison, omit 50 ms on either edge.
            error = abs(curve[5:-5] - pitch[5:-5])
            counts = result.setdefault("held" if i else name, Counter())
            counts.update(notes=1, frames=int(np.isfinite(pitch[5:-5]).sum()),
                          within_10=int((error <= .1).sum()), within_50=int((error <= .5).sum()))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--techs", type=Path, help="Use pairs mixed from isolated Guitar-TECHS recordings")
    parser.add_argument("--selector", type=Path, default=Path("runs/neural.npz"))
    args = parser.parse_args()
    if args.techs:
        seed = 287 if args.seed is None else args.seed
        output = evaluate(recorded_examples(args.techs, load_model(args.selector), seed))
    else:
        seed = 3450 if args.seed is None else args.seed
        output = {n: evaluate(examples(n, seed + n)) for n in (1, 2, 4)}
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
