"""GuitarSet evaluation on players excluded from fitting."""

import argparse
import io
import json
from collections import Counter, defaultdict, deque
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from .audio import best_string, detect, features, fit, lowest, predict, read_audio, score_notes
from .fingering import ACOUSTIC_WEIGHT, Note, assign_frets


def note_events(data):
    for track in data["annotations"]:
        if track["namespace"] != "note_midi":
            continue
        # GuitarSet numbers from the bass string, guitar tab from the treble string.
        string = 6 - int(track["annotation_metadata"]["data_source"])
        for event in track["data"]:
            note = Note(event["time"], round(event["value"]), string)
            if 1 <= string <= 6 and 0 <= note.fret <= 22:
                yield note, event


def annotations(data):
    return sorted((note for note, _ in note_events(data)), key=lambda n: n.time)


def recordings(root, players, parse=annotations, *, part="solo"):
    with ZipFile(root / "annotation.zip") as labels, ZipFile(root / "audio_mono-mic.zip") as audio:
        for name in sorted(labels.namelist()):
            if not name.endswith(f"_{part}.jams") or name[:2] not in players:
                continue
            truth = parse(json.loads(labels.read(name)))
            wav = io.BytesIO(audio.read(name.replace(".jams", "_mic.wav")))
            samples, rate = read_audio(wav)
            yield name, samples, rate, truth


def train(root):
    rows, strings = [], []
    for _, samples, rate, truth in recordings(root, {"00", "01", "02", "03"}):
        for note in truth:
            rows.append(features(samples, rate, note.time, note.midi))
            strings.append(note.string)
    if not rows:
        raise ValueError("No training notes found")
    # The first three columns are the intercept, pitch and squared pitch.
    pitch_only = fit(np.asarray(rows)[:, :3], strings)
    return fit(rows, strings), pitch_only


def matching_pairs(truth, estimates, *, tab=False):
    """Match earliest eligible onsets one to one in each pitch or tab group."""
    def key(note):
        return (note.midi, note.string) if tab else note.midi

    remaining = defaultdict(deque)
    for note in truth:
        remaining[key(note)].append(note)
    for note in estimates:
        queue = remaining[key(note)]
        while queue and queue[0].time < note.time - 0.050 - 1e-9:
            queue.popleft()
        if queue and queue[0].time <= note.time + 0.050 + 1e-9:
            yield queue.popleft(), note


def matches(truth, estimates, *, tab=False):
    return sum(1 for _ in matching_pairs(truth, estimates, tab=tab))


def evaluate(root, player, weights, pitch_only, acoustic_weight=ACOUSTIC_WEIGHT, *, suppress_retriggers=False):
    totals = Counter()
    for _, samples, rate, truth in recordings(root, {player}):
        events = detect(samples, rate, suppress_retriggers=suppress_retriggers)
        scores = score_notes(samples, rate, events, weights)
        acoustic = [Note(t, midi, best_string(midi, row)) for (t, midi), row in zip(events, scores, strict=True)]
        hand = assign_frets(events, scores, 0)
        combined = assign_frets(events, scores, acoustic_weight)
        totals.update(tracks=1, reference=len(truth), predicted=len(events),
                      pitches=matches(truth, combined), tabs=matches(truth, combined, tab=True),
                      acoustic_tabs=matches(truth, acoustic, tab=True), hand_tabs=matches(truth, hand, tab=True))

        known = [(n.time, n.midi) for n in truth]
        rows = []
        for n in truth:
            x = features(samples, rate, n.time, n.midi)
            rows.append(x @ weights)
            totals["lowest"] += int(lowest(n.midi) == n.string)
            totals["pitch_only"] += int(predict(n.midi, x[:3], pitch_only) == n.string)
            totals["learned"] += int(best_string(n.midi, rows[-1]) == n.string)
        for key, weight in [("hand", 0), ("combined", acoustic_weight)]:
            path = assign_frets(known, np.asarray(rows), weight)
            totals[key] += sum(a.string == b.string for a, b in zip(truth, path, strict=True))
    if not totals["reference"]:
        raise ValueError("No evaluation notes found")
    denom = totals["reference"] + totals["predicted"]
    return {
        "player": player, "counts": dict(totals),
        "acoustic_weight": acoustic_weight,
        "suppress_retriggers": suppress_retriggers,
        "note_f1": 2 * totals["pitches"] / denom,
        "tab_f1": 2 * totals["tabs"] / denom,
        "acoustic_tab_f1": 2 * totals["acoustic_tabs"] / denom,
        "hand_tab_f1": 2 * totals["hand_tabs"] / denom,
        "known_pitch_and_onset": {
            "lowest_fret_accuracy": totals["lowest"] / totals["reference"],
            "pitch_only_accuracy": totals["pitch_only"] / totals["reference"],
            "learned_accuracy": totals["learned"] / totals["reference"],
            "hand_accuracy": totals["hand"] / totals["reference"],
            "combined_accuracy": totals["combined"] / totals["reference"],
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--player", choices=["04", "05"], default="04")
    parser.add_argument("--model", type=Path, default=Path("runs/strings.npy"))
    parser.add_argument("--acoustic-weight", type=float, default=ACOUSTIC_WEIGHT)
    parser.add_argument("--suppress-retriggers", action="store_true",
                        help="Filter possible extra attacks during bends and vibrato")
    args = parser.parse_args()
    weights, pitch_only = train(args.data)
    args.model.parent.mkdir(exist_ok=True, parents=True)
    with args.model.open("wb") as output:
        np.save(output, weights)
    result = evaluate(args.data, args.player, weights, pitch_only, args.acoustic_weight,
                      suppress_retriggers=args.suppress_retriggers)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
