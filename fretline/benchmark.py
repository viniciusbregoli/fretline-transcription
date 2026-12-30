"""GuitarSet evaluation on players excluded from fitting."""

import argparse
import io
import json
import runpy
from collections import Counter, defaultdict, deque
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from .audio import Note, features, fit, lowest, predict, read_audio, transcribe


def annotations(data):
    notes = []
    for track in data["annotations"]:
        if track["namespace"] != "note_midi":
            continue
        # GuitarSet numbers from the bass string, guitar tab from the treble string.
        string = 6 - int(track["annotation_metadata"]["data_source"])
        for event in track["data"]:
            note = Note(event["time"], round(event["value"]), string)
            if 1 <= string <= 6 and 0 <= note.fret <= 22:
                notes.append(note)
    return sorted(notes, key=lambda n: n.time)


def recordings(root, players):
    with ZipFile(root / "annotation.zip") as labels, ZipFile(root / "audio_mono-mic.zip") as audio:
        for name in sorted(labels.namelist()):
            if not name.endswith("_solo.jams") or name[:2] not in players:
                continue
            truth = annotations(json.loads(labels.read(name)))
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


def matches(truth, estimates, *, tab=False):
    """Match earliest eligible onsets one to one in each pitch or tab group."""
    def key(note):
        return (note.midi, note.string) if tab else note.midi

    remaining = defaultdict(deque)
    for note in truth:
        remaining[key(note)].append(note.time)
    hits = 0
    for note in estimates:
        queue = remaining[key(note)]
        while queue and queue[0] < note.time - 0.050 - 1e-9:
            queue.popleft()
        if queue and queue[0] <= note.time + 0.050 + 1e-9:
            hits += 1
            queue.popleft()
    return hits


def evaluate(root, player, weights, pitch_only, assign_frets=None):
    totals = Counter()
    for _, samples, rate, truth in recordings(root, {player}):
        estimated = transcribe(samples, rate, weights)
        totals.update(tracks=1, reference=len(truth), predicted=len(estimated),
                      pitches=matches(truth, estimated), tabs=matches(truth, estimated, tab=True))
        if assign_frets:
            path = assign_frets([{"midi": n.midi} for n in truth])
            totals["urdr"] += sum(n.string == pos["string"] for n, pos in zip(truth, path, strict=True))
        for n in truth:
            x = features(samples, rate, n.time, n.midi)
            totals["lowest"] += int(lowest(n.midi) == n.string)
            totals["pitch_only"] += int(predict(n.midi, x[:3], pitch_only) == n.string)
            totals["learned"] += int(predict(n.midi, x, weights) == n.string)
    if not totals["reference"]:
        raise ValueError("No evaluation notes found")
    denom = totals["reference"] + totals["predicted"]
    result = {
        "player": player, "counts": dict(totals),
        "note_f1": 2 * totals["pitches"] / denom,
        "tab_f1": 2 * totals["tabs"] / denom,
        "known_pitch_and_onset": {
            "lowest_fret_accuracy": totals["lowest"] / totals["reference"],
            "pitch_only_accuracy": totals["pitch_only"] / totals["reference"],
            "learned_accuracy": totals["learned"] / totals["reference"],
        },
    }
    if assign_frets:
        result["known_pitch_and_onset"]["urdr_accuracy"] = totals["urdr"] / totals["reference"]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--player", choices=["04", "05"], default="04")
    parser.add_argument("--model", type=Path, default=Path("runs/strings.npy"))
    parser.add_argument("--urdr-tab", type=Path, help="Run a trusted local Urdr engine/tab.py for comparison")
    args = parser.parse_args()
    assign = runpy.run_path(str(args.urdr_tab))["assign_frets"] if args.urdr_tab else None
    weights, pitch_only = train(args.data)
    args.model.parent.mkdir(exist_ok=True, parents=True)
    with args.model.open("wb") as output:
        np.save(output, weights)
    print(json.dumps(evaluate(args.data, args.player, weights, pitch_only, assign), indent=2))


if __name__ == "__main__":
    main()
