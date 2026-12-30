"""Contrast short bends with fret changes at the same pitches and durations."""

import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path

import numpy as np

from . import lead
from .curves import HOP, melody
from .expression_benchmark import waveform
from .fingering import OPEN
from .network import load_model
from .polyphony import TimedNote
from .spectrum import RATE

EXAMPLES = ("bend", "release", "slide", "jump", "pick", "vibrato")


def render(kind, midi, steps, duration, saturated, rng):
    detuning = rng.uniform(-.12, .22)
    t = np.arange(round(duration * RATE)) / RATE
    width = min(.16, .45 * duration)
    start = min(.08, .22 * duration)
    rise = .5 - .5 * np.cos(np.pi * np.clip((t - start) / width, 0, 1))
    movement = steps * rise
    if kind == "release":
        hold = start + width + .05 * duration
        phase = np.clip((t - hold) / (duration - hold), 0, 1)
        movement -= steps * (.5 - .5 * np.cos(np.pi * phase))
    elif kind == "slide":
        movement = np.rint(movement)
    elif kind == "jump":
        movement = steps * (rise > .5)
    elif kind == "vibrato":
        movement = .28 * np.sin(2 * np.pi * 7 * t)
    elif kind == "pick":
        movement = np.zeros_like(t)

    frequency = 440 * 2 ** ((movement + detuning + midi - 69) / 12)
    x = waveform(t, frequency, rng)
    if kind == "pick":
        cut = round((start + .5 * width) * RATE)
        frequency[cut:] *= 2 ** (steps / 12)
        x[cut:] = waveform(t[:-cut], frequency[cut:], rng)
    if saturated:
        x = np.tanh(2 * x)
    x *= np.clip((duration - t) / .016, 0, 1)
    x = np.pad(.6 * x / abs(x).max(), RATE // 10)
    return x + rng.normal(0, .0015, len(x)), 69 + 12 * np.log2(frequency[::HOP] / 440)


def pluck(kind, midi, steps, duration, saturated, rng):
    return render(kind, midi, steps, duration, saturated, rng)[0]


def measure_motion(counts, truth, steps, note):
    # Omit the 20 ms at each edge where half the pitch window is silent.
    # A missed pick or a truncated release still costs every missing frame.
    counts["frames"] += len(truth) - 4
    if note is None:
        return
    counts["height_error_cents"] += abs(note.bend - 100 * steps)
    for index, target in enumerate(truth[2:-2], start=2):
        frame = 10 + index - round(note.time * 100)
        if 0 <= frame < len(note.curve) and note.curve[frame] is not None:
            counts["tracked"] += 1
            counts["within_5_cents"] += int(abs(note.curve[frame] - target) <= .05)


def evaluate(seed, model=None, *, offset=0, pitches=(45, 52, 59, 62, 68, 76)):
    results = {}
    for kind in EXAMPLES:
        rng = np.random.default_rng(seed)
        counts = Counter()
        for midi, steps, duration, saturated in product(pitches, (1, 2, 3), (.16, .21, .26, .32, .48), (False, True)):
            x, truth = render(kind, midi, steps, duration, saturated, rng)
            if model is None:
                # Propose a single pick even for the controls. The detector
                # must reject steps without help from a second onset.
                string = int(np.flatnonzero((OPEN < midi) & (midi + 3 - OPEN <= 22))[0]) + 1
                picks = [TimedNote(.1, midi + offset, string, .1 + duration)]
                notes = lead.track(x, picks, melody(x, picks))
            else:
                notes = lead.transcribe(x, RATE, model)
            markers = [n for n in notes if n.bend]
            hits = [n for n in markers if n.midi == midi and abs(n.time - .1) <= .050000001]
            counts.update(clips=1, markers=len(markers))
            if kind in ("bend", "release"):
                counts["matches"] += int(bool(hits))
                counts["within_20"] += int(bool(hits) and abs(hits[0].bend - 100 * steps) <= 20)
                measure_motion(counts, truth, steps, hits[0] if hits else None)
        results[kind] = counts
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=446)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--model", type=Path, help="Run from audio instead of supplying a pick")
    source.add_argument("--high", action="store_true", help="Propose a pitch one semitone too high")
    args = parser.parse_args()
    model = load_model(args.model) if args.model else None
    print(json.dumps(evaluate(args.seed, model, offset=int(args.high)), indent=2))


if __name__ == "__main__":
    main()
