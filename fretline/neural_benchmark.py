"""Fit and score the polyphonic guitar model on GuitarSet microphone recordings."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from .benchmark import matching_pairs, note_events, recordings
from .network import load_model
from .polyphony import STEP, TimedNote, transcribe
from .spectrum import PITCHES, spectrum

TRAIN_PLAYERS = {"00", "01", "02", "03"}
PARTS = ("solo", "comp")


def timed_annotations(data):
    notes = [TimedNote(n.time, n.midi, n.string, n.time + event["duration"])
             for n, event in note_events(data)]
    return sorted(notes, key=lambda n: n.time)


def targets(frames, notes):
    y = np.zeros((frames, len(PITCHES), 8), dtype=np.float32)
    for note in notes:
        pitch = note.midi - int(PITCHES[0])
        frame = round(note.time / STEP)
        stop = max(frame + 1, round(note.end / STEP))
        y[frame:stop, pitch, 1] = 1
        y[frame:stop, pitch, 1 + note.string] = 1
        # A pluck can fall between frames. Only the nearest frame has a full target.
        for j, value in enumerate([0.18, 0.65, 1, 0.65, 0.18], frame - 2):
            if 0 <= j < frames:
                y[j, pitch, 0] = max(value, y[j, pitch, 0])
    return y


def training_data(root, players):
    for part in PARTS:
        for _, samples, rate, notes in recordings(root, players, timed_annotations, part=part):
            x = spectrum(samples, rate)
            yield x, targets(len(x), notes)


def score(truth, notes):
    counts = Counter(tracks=1, reference=len(truth), predicted=len(notes))
    for key, tab in [("pitches", False), ("tabs", True)]:
        for reference, predicted in matching_pairs(truth, notes, tab=tab):
            counts[key] += 1
            tolerance = max(0.05, 0.2 * (reference.end - reference.time))
            if abs(reference.end - predicted.end) <= tolerance + 1e-9:
                counts[key + "_with_end"] += 1
    return counts


def evaluate(root, player, model, part):
    counts = Counter()
    for _, samples, rate, truth in recordings(root, {player}, timed_annotations, part=part):
        notes = transcribe(samples, rate, model)
        counts.update(score(truth, notes))
    if not counts["reference"]:
        raise ValueError("No evaluation notes found")
    denom = counts["reference"] + counts["predicted"]
    return {"player": player, "part": part, "counts": dict(counts),
            "note_f1": 2 * counts["pitches"] / denom, "tab_f1": 2 * counts["tabs"] / denom,
            "note_with_end_f1": 2 * counts["pitches_with_end"] / denom,
            "tab_with_end_f1": 2 * counts["tabs_with_end"] / denom}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--model", type=Path, default=Path("runs/neural.npz"))
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--player", choices=sorted(TRAIN_PLAYERS | {"04"}), default="04")
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
    parser.add_argument("--steps", type=int, default=4500)
    args = parser.parse_args()
    if args.train:
        from .training import fit

        players = TRAIN_PLAYERS - {args.player}
        fit(training_data(args.data, players), args.model, args.device, args.steps, players)
    with np.load(args.model, allow_pickle=False) as model_data:
        if args.player in model_data["training_players"]:
            parser.error("Choose a model trained without the evaluation player")
    model = load_model(args.model)
    print(json.dumps([evaluate(args.data, args.player, model, part) for part in PARTS], indent=2))


if __name__ == "__main__":
    main()
