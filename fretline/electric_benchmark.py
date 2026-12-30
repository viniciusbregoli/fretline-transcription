"""Compare tablature to the string pickup on the Guitar-TECHS pieces or bending exercises."""

import argparse
from collections import Counter
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from . import lead
from .benchmark import matching_pairs
from .bend_strings import check_strings
from .calibrate import calibrate
from .network import load_model
from .neural_benchmark import score
from .polyphony import TimedNote, analyze, transcribe
from .samples import plucks
from .spectrum import RATE
from .techs import recording


def annotations(messages):
    """Read a merged MIDI stream with delta times in seconds. Channel 1 is high E."""
    active = {}
    result = []
    time = 0.0
    for message in messages:
        time += message.time
        if message.type not in ("note_on", "note_off"):
            continue
        key = message.note, message.channel + 1
        start = active.pop(key, None)
        if start is not None and time - start >= 0.04 - 1e-9:
            result.append(TimedNote(start, *key, time))
        if message.type == "note_on" and message.velocity:
            active[key] = time
    return sorted(result, key=lambda n: n.time)


def reference(root):
    import mido

    pieces = {}
    with ZipFile(root / "P3_music.zip") as archive:
        for index in range(1, 13):
            name = f"{index:02d}"
            data = io.BytesIO(archive.read(f"P3_music/midi/midi_{name}.mid"))
            notes = annotations(mido.MidiFile(file=data))
            if not notes or any(n.string > 6 for n in notes):
                raise ValueError(f"Invalid string channels in P3 piece {name}")
            pieces[name] = notes
    return pieces


def evaluate(root, model, pieces, source):
    totals = Counter()
    details = {}
    for name, notes in pieces.items():
        samples = recording(root, "P3", source, name, group="music")
        estimates = transcribe(samples, RATE, model)
        detail = score(notes, estimates)
        detail["high_reference"] = sum(12 <= n.fret <= 22 for n in notes)
        detail["high_predictions"] = sum(12 <= n.fret <= 22 for n in estimates)
        detail["high_tabs"] = sum(12 <= n.fret <= 22 for n, _ in matching_pairs(notes, estimates, tab=True))
        totals.update(detail)
        details[name] = dict(detail)
    denom = totals["predicted"] + totals["reference"]
    return dict(
        counts=dict(totals),
        note_f1=2 * totals["pitches"] / denom,
        tab_f1=2 * totals["tabs"] / denom,
        note_with_end_f1=2 * totals["pitches_with_end"] / denom,
        tab_with_end_f1=2 * totals["tabs_with_end"] / denom,
        pieces=details,
    )


def bend_counts(truth, original, revised):
    # Match once, before examining the string, to keep the same denominator.
    lookup = {id(n): q for q, n in matching_pairs(truth, original)}
    counts = Counter()
    for before, after in zip(original, revised, strict=True):
        if not before.bend:
            continue
        counts["markers"] += 1
        ref = lookup.get(id(before))
        if ref is not None:
            counts.update(matches=1, before=int(before.string == ref.string), after=int(after.string == ref.string),
                          lost=int(before.string == ref.string != after.string))
    return counts


def bending_exercises(root, model):
    import mido

    results = {}
    gap = np.zeros(RATE // 5, dtype=np.float32)
    for player in ("P1", "P2"):
        stem = f"{player}_techniques"
        with ZipFile(root / (stem + ".zip")) as archive:
            midi = archive.read(f"{stem}/midi/midi_Bendings.mid")
        truth = annotations(mido.MidiFile(file=io.BytesIO(midi)))
        for source in ("directinput", "micamp"):
            audio = recording(root, player, source, "Bendings")
            run = recording(root, player, source, "allsinglenotes")
            setup = np.concatenate([np.r_[x[:2 * RATE], gap] for _, fret, x in plucks(run) if not fret])
            modes = {}
            for label, profile in [("automatic", None), ("calibrated", calibrate(setup, RATE))]:
                notes, mono, pitch = analyze(audio, RATE, model, profile=profile)
                original = lead.track(mono, notes, pitch)
                revised = check_strings(mono, original, profile, model.string_profiles)
                modes[label] = bend_counts(truth, original, revised)
            results[f"{player}_{source}"] = modes
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--techs", type=Path, default=Path("data/techs"))
    parser.add_argument("--model", type=Path, default=Path("runs/neural.npz"))
    parser.add_argument("--bends", action="store_true", help="Check string changes in the P1 and P2 bending exercises")
    args = parser.parse_args()
    model = load_model(args.model)
    if args.bends:
        print(json.dumps(bending_exercises(args.techs, model), indent=2))
        return
    pieces = reference(args.techs)
    results = {source: evaluate(args.techs, model, pieces, source) for source in ("micamp", "directinput")}
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
