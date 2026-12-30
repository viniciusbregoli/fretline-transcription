"""Build one offline studio with guitar studies and a shared playback instrument."""

import argparse
from pathlib import Path
from zipfile import ZipFile

from . import electric_study, player, polyphony, string_study, study
from .network import load_model
from .samples import load_bank
from .studio import package


def duet(root, name, title, first, model):
    def part(label):
        return player.guitarset_take(root, name, label, title, model, polyphony.transcribe)

    data = part(first)
    data["partner"] = part("comp" if first == "solo" else "solo")
    return data


def studies(root, techs, compact, acoustic, electric, bank):
    return [
        ("vibrato", study.study(techs, electric, bank=bank)),
        ("unison", electric_study.comparison(techs, compact, electric, 11, pairs=True, bank=bank)),
        ("position", electric_study.comparison(techs, compact, electric, 9, bank=bank)),
        ("duet", duet(root, "04_Rock1-90-C#", "Rock in C#", "solo", acoustic)),
        ("backing", duet(root, "04_BN3-119-G", "Bossa nova in G", "comp", acoustic)),
    ]


def document(pieces, electric, acoustic, bank):
    # The first piece already lives in the player. Only the library needs the
    # rest of the recordings and the alternate model.
    (lesson, first), *rest = pieces
    library = dict(first=lesson, acoustic=package(acoustic),
                   pieces=[dict(lesson=name, data=data) for name, data in rest])
    return player.document(first, electric, bank=bank, library=library)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--techs", type=Path, default=Path("data/techs"))
    parser.add_argument("--egipt", type=Path, help="Include the two-note study from EG-IPT.zip")
    parser.add_argument("--compact", type=Path, default=Path("runs/neural.npz"))
    parser.add_argument("--electric", type=Path, default=Path("runs/auto-electric.npz"))
    parser.add_argument("--acoustic", type=Path, default=Path("runs/auto-acoustic.npz"))
    parser.add_argument("--samples", type=Path, default=Path("runs/electric.npz"))
    parser.add_argument("--output", type=Path, default=Path("runs/studio.html"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output path")
    electric, acoustic = load_model(args.electric), load_model(args.acoustic)
    bank = load_bank(args.samples)
    pieces = studies(args.data, args.techs, load_model(args.compact), acoustic, electric, bank)
    if args.egipt:
        with ZipFile(args.egipt) as archive:
            pieces.append(("strings", string_study.study(archive, electric)))
    html = document(pieces, electric, acoustic, bank)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as output:
        output.write(html)


if __name__ == "__main__":
    main()
