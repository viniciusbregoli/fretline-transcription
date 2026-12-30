"""Fit and score the polyphonic guitar model on GuitarSet microphone recordings."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from .benchmark import matching_pairs, note_events, recordings
from .calibrate import Profile
from .curves import anchors, string_pitch
from .network import LAYOUTS, load_model
from .pitch_benchmark import reference
from .polyphony import STEP, TimedNote, analyze
from .spectrum import PITCHES, RATE, spectrum

TRAIN_PLAYERS = {"00", "01", "02", "03"}
PARTS = ("solo", "comp")


def timed_annotations(data):
    notes = [TimedNote(n.time, n.midi, n.string, n.time + event["duration"])
             for n, event in note_events(data)]
    return sorted(notes, key=lambda n: n.time)


def targets(frames, notes, *, releases=False):
    y = np.zeros((frames, len(PITCHES), 9 if releases else 8), dtype=np.float32)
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
        if releases:
            for j, value in enumerate([0.25, 0.7, 1, 0.7, 0.25], stop - 2):
                if 0 <= j < frames:
                    y[j, pitch, 8] = max(value, y[j, pitch, 8])
    return y


def training_data(root, players, *, releases=False, electric=None):
    for part in PARTS:
        for _, samples, rate, notes in recordings(root, players, timed_annotations, part=part):
            x = spectrum(samples, rate)
            yield x, targets(len(x), notes, releases=releases)
    if electric:
        from .augmentation import phrases

        for samples, notes in phrases(root, electric, players, timed_annotations):
            x = spectrum(samples, RATE)
            yield x, targets(len(x), notes, releases=releases)


def score(truth, notes):
    counts = Counter(tracks=1, reference=len(truth), predicted=len(notes))
    for key, tab in [("pitches", False), ("tabs", True)]:
        for reference, predicted in matching_pairs(truth, notes, tab=tab):
            counts[key] += 1
            tolerance = max(0.05, 0.2 * (reference.end - reference.time))
            if abs(reference.end - predicted.end) <= tolerance + 1e-9:
                counts[key + "_with_end"] += 1
    return counts


def annotations_with_pitch(data):
    contours = {6 - int(track["annotation_metadata"]["data_source"]): track["data"]
                for track in data["annotations"] if track["namespace"] == "pitch_contour"}
    return timed_annotations(data), contours


def pitch_score(notes, measured, contours):
    """Score the predicted string too. Each ringing string counts once per frame."""
    times = np.arange(len(measured)) / 100
    hz = np.stack([reference([contours[s]], times)[1] for s in range(1, 7)], axis=1)
    voiced = hz > 0
    together = voiced & (voiced.sum(axis=1, keepdims=True) >= 2)
    fixed = anchors(notes, len(times))
    target = 69 + 12 * np.log2(np.maximum(1, hz) / 440)
    return Counter(reference_frames=int(voiced.sum()), predicted_frames=int(np.isfinite(measured).sum()),
                   within_10=int((voiced & (abs(measured - target) <= 0.1)).sum()),
                   within_50=int((voiced & (abs(measured - target) <= 0.5)).sum()),
                   overlap_frames=int(together.sum()),
                   overlap_within_10=int((together & (abs(measured - target) <= 0.1)).sum()),
                   fixed_overlap_within_10=int((together & (abs(fixed - target) <= 0.1)).sum()))


def evaluate(root, player, model, part, *, pitch=False, profile=None):
    if profile and player in profile.training_players:
        raise ValueError("Choose a profile calibrated without the evaluation player")
    counts = Counter()
    for _, samples, rate, labels in recordings(root, {player}, annotations_with_pitch, part=part):
        truth, contours = labels
        notes, mono, dominant = analyze(samples, rate, model, profile=profile)
        counts.update(score(truth, notes))
        if pitch:
            counts.update(pitch_score(notes, string_pitch(mono, notes, dominant), contours))
    if not counts["reference"]:
        raise ValueError("No evaluation notes found")
    denom = counts["reference"] + counts["predicted"]
    result = {"player": player, "part": part, "counts": dict(counts),
              "note_f1": 2 * counts["pitches"] / denom, "tab_f1": 2 * counts["tabs"] / denom,
              "note_with_end_f1": 2 * counts["pitches_with_end"] / denom,
              "tab_with_end_f1": 2 * counts["tabs_with_end"] / denom}
    if profile:
        result["calibration_players"] = profile.training_players
    if pitch:
        frames = counts["reference_frames"] + counts["predicted_frames"]
        overlap = counts["overlap_frames"]
        result.update(pitch_f1_10=2 * counts["within_10"] / frames if frames else None,
                      pitch_f1_50=2 * counts["within_50"] / frames if frames else None,
                      overlap_recall_10=counts["overlap_within_10"] / overlap if overlap else None,
                      fixed_overlap_recall_10=counts["fixed_overlap_within_10"] / overlap if overlap else None)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--model", type=Path)
    parser.add_argument("--architecture", choices=LAYOUTS, help="Network layout for training")
    parser.add_argument("--electric", type=Path, help="Add training phrases using Guitar-TECHS single notes")
    parser.add_argument("--profile", type=Path, help="Use a string profile from fretline.calibrate")
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--pitch", action="store_true", help="Also score per-string pitch contours")
    parser.add_argument("--player", choices=sorted(TRAIN_PLAYERS | {"04"}), default="04")
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
    parser.add_argument("--steps", type=int, default=4500)
    args = parser.parse_args()
    if args.architecture and not args.train:
        parser.error("--architecture only applies to training. Evaluation reads the saved layout.")
    if args.electric and not args.train:
        parser.error("--electric only applies to training")
    architecture = args.architecture or "compact"
    if args.model is None:
        stem = "neural" if architecture == "compact" else architecture
        args.model = Path("runs") / (stem + ("-electric" if args.electric else "") + ".npz")
    if args.train:
        from .training import fit

        players = TRAIN_PLAYERS - {args.player}
        recordings = training_data(args.data, players, releases=architecture != "compact", electric=args.electric)
        fit(recordings, args.model, args.device, args.steps, players, architecture=architecture)
    with np.load(args.model, allow_pickle=False) as model_data:
        if args.player in model_data["training_players"]:
            parser.error("Choose a model trained without the evaluation player")
    model = load_model(args.model)
    profile = Profile.load(args.profile) if args.profile else None
    results = [evaluate(args.data, args.player, model, part, pitch=args.pitch, profile=profile) for part in PARTS]
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
