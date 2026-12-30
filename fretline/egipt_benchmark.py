"""Check lead techniques and string choices on isolated EG-IPT guitar recordings."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from .idmt_benchmark import audio
from .lead import transcribe
from .network import load_model
from .spectrum import RATE


KINDS = ("slide", "hammer-on", "pull-off", "bend", "staccato", "vibrato")
DISTANCES = {"slide-halftone": 1, "slide-wholetone": 2}


def recordings(archive, pickup, mic, kinds):
    for name in archive.namelist():
        path = PurePosixPath(name)
        if (path.parts[:3] != ("EG-IPT", "HB-" + pickup, mic) or len(path.parts) != 5
                or path.parts[3] not in kinds or path.suffix != ".wav"):
            continue
        _, technique, _, string, _ = path.stem.split("_")
        if string not in ("1s", "2s", "3s", "4s", "5s", "6s"):
            raise ValueError(f"Unknown guitar string in {name}")
        if path.parts[3] == "slide" and technique not in DISTANCES:
            raise ValueError(f"Unknown slide interval in {name}")
        yield name, technique, int(string[0])


def counts(technique, string, notes):
    # Filenames give technique and string. For slides they give the size
    # of the interval, with no signed direction, onset or starting pitch.
    distance = DISTANCES.get(technique)
    slides = [n for n in notes if n.slide]
    correct = len(slides) == 1 and abs(slides[0].slide) == distance
    return Counter(
        clips=1, notes=len(notes), empty=int(not notes),
        bend=int(any(n.bend for n in notes)), vibrato=int(any(n.vibrato for n in notes)),
        slide_reference=int(distance is not None), slide_predicted=int(bool(slides)),
        slide_matches=int(bool(distance and slides)), slide_distance=int(correct),
        slide_one_pick=int(correct and len(notes) == 1),
        slide_string=int(correct and len(notes) == 1 and slides[0].string == string),
    )


def evaluate(archive, model, *, pickup="couple", mic="DI", kinds=KINDS):
    classes = defaultdict(Counter)
    total = Counter()
    for name, technique, string in recordings(archive, pickup, mic, kinds):
        notes = transcribe(audio(archive, name), RATE, model)
        result = counts(technique, string, notes)
        classes[technique].update(result)
        total.update(result)
    if not total:
        raise ValueError("No matching clips in EG-IPT archive")
    n = total["slide_reference"] + total["slide_predicted"]
    return dict(pickup=pickup, mic=mic, counts=total, classes=dict(sorted(classes.items())),
                slide_f1=2 * total["slide_matches"] / n if n else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("data/EG-IPT.zip"))
    parser.add_argument("--model", type=Path, default=Path("runs/ensemble-electric.npz"))
    parser.add_argument("--pickup", choices=("couple", "bridge", "neck"), default="couple")
    parser.add_argument("--mic", choices=("DI", "dyn", "cond", "rib", "bucket", "room"), default="DI")
    parser.add_argument("--kinds", choices=KINDS, nargs="+", default=KINDS)
    args = parser.parse_args()
    with ZipFile(args.archive) as archive:
        result = evaluate(archive, load_model(args.model), pickup=args.pickup, mic=args.mic, kinds=args.kinds)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
