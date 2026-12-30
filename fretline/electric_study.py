"""Play two transcriptions of the same Guitar-TECHS performance against its MIDI pickup."""

import argparse
from pathlib import Path

from . import player
from .electric_benchmark import reference
from .network import load_model
from .polyphony import transcribe
from .samples import SOURCE, load_bank
from .spectrum import RATE
from .techs import recording


def comparison(root, compact, electric, piece=9, source="micamp", *, bank=None, pairs=False):
    number = f"{piece:02d}"
    audio = recording(root, "P3", source, number, group="music")
    # Both models receive the same waveform before opening any pickup labels.
    if pairs:
        versions = ("Standard", "Double stops")
        estimates = [transcribe(audio, RATE, electric, pairs=enabled) for enabled in (False, True)]
    else:
        versions = ("Compact", "Electric")
        estimates = [transcribe(audio, RATE, model) for model in (compact, electric)]
    labels = reference(root)[number]
    title = "From the twelfth fret" if piece == 9 else f"Electric guitar · Piece {number}"
    if pairs and piece == 11:
        title = "Bending into unison"
    signal = "Amp" if source == "micamp" else "Direct"
    origin = f"Guitar-TECHS · P3 · Piece {number} · {signal}"
    credit = ("P3 recording resampled to 16 kHz. Positions from the MIDI pickup. "
              "The electric model handles new imports.")
    if not bank or SOURCE not in bank["credit"]:
        credit += " · " + SOURCE
    tabs = []
    for name, notes in zip(versions, estimates, strict=True):
        data = player.recording_data(audio, RATE, notes, title, labels, origin)
        data.update(part=name, versions=versions, referenceName="MIDI pickup", credit=credit)
        tabs.append(data)
    first, second = tabs
    if pairs:
        second["pairs"] = True
    del first["audio"], first["peaks"]
    second["partner"] = first
    return second


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--techs", type=Path, default=Path("data/techs"))
    comparison_mode = parser.add_mutually_exclusive_group()
    comparison_mode.add_argument("--compact", type=Path, default=Path("runs/neural.npz"))
    comparison_mode.add_argument("--double-stops", action="store_true",
                                 help="Compare two decoders with the same electric model")
    parser.add_argument("--electric", type=Path, default=Path("runs/auto-electric.npz"))
    parser.add_argument("--piece", type=int, default=9, choices=range(1, 13))
    parser.add_argument("--source", choices=["micamp", "directinput"], default="micamp")
    parser.add_argument("--samples", type=Path, help="Add the guitar built with fretline.samples")
    parser.add_argument("--output", type=Path, default=Path("runs/high-frets.html"))
    args = parser.parse_args()
    electric = load_model(args.electric)
    bank = load_bank(args.samples) if args.samples else None
    compact = None if args.double_stops else load_model(args.compact)
    data = comparison(args.techs, compact, electric, args.piece, args.source, bank=bank, pairs=args.double_stops)
    document = player.document(data, electric, bank=bank)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x") as output:
        output.write(document)


if __name__ == "__main__":
    main()
