"""Compare tablature to the string pickup on the twelve Guitar-TECHS P3 pieces."""

import argparse
from collections import Counter
import io
import json
from pathlib import Path
from zipfile import ZipFile

from .benchmark import matching_pairs
from .network import load_model
from .neural_benchmark import score
from .polyphony import TimedNote, transcribe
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--techs", type=Path, default=Path("data/techs"))
    parser.add_argument("--model", type=Path, default=Path("runs/neural.npz"))
    args = parser.parse_args()
    model = load_model(args.model)
    pieces = reference(args.techs)
    results = {source: evaluate(args.techs, model, pieces, source) for source in ("micamp", "directinput")}
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
