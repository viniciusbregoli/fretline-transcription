"""Check lead techniques and string choices on isolated EG-IPT guitar recordings."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np

from .calibrate import calibrate
from .idmt_benchmark import audio
from .lead import transcribe
from .network import load_model
from .spectrum import RATE


KINDS = ("slide", "hammer-on", "pull-off", "bend", "staccato", "vibrato")
DISTANCES = {"slide-halftone": 1, "slide-wholetone": 2}
RELEASES = {"bend-down-halftone": 100, "bend-down-wholetone": 200}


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
    height = RELEASES.get(technique)
    raised = [n for n in notes if n.prebend]
    released = len(raised) == 1 and height is not None and abs(raised[0].prebend - height) < 50
    return Counter(
        clips=1, notes=len(notes), empty=int(not notes),
        bend=int(any(n.bend for n in notes)), vibrato=int(any(n.vibrato for n in notes)),
        slide_reference=int(distance is not None), slide_predicted=int(bool(slides)),
        slide_matches=int(bool(distance and slides)), slide_distance=int(correct),
        slide_one_pick=int(correct and len(notes) == 1),
        slide_string=int(correct and len(notes) == 1 and slides[0].string == string),
        prebend_reference=int(height is not None), prebend_predicted=int(bool(raised)),
        prebend_matches=int(bool(height and raised)), prebend_one_pick=int(released and len(notes) == 1),
        prebend_string=int(released and len(notes) == 1 and raised[0].string == string),
    )


def open_strings(archive, pickup, mic):
    # The -02 take at the beginning of each staccato run is the open string.
    clips = [(s, name) for name, _, s in recordings(archive, pickup, mic, ("staccato",))
             if name.split("_")[-3].endswith("-02")]
    if len(clips) != 6 or len(dict(clips)) != 6:
        raise ValueError("Expected six open staccato plucks")
    silence = np.zeros(RATE // 5, dtype=np.float32)
    take = np.concatenate([np.r_[audio(archive, name), silence] for _, name in sorted(clips, reverse=True)])
    return take, {name for _, name in clips}


def evaluate(archive, model, *, pickup="couple", mic="DI", kinds=KINDS, calibrated=False):
    profile, exclude = None, set()
    if calibrated:
        take, exclude = open_strings(archive, pickup, mic)
        profile = calibrate(take, RATE)
    classes = defaultdict(Counter)
    total = Counter()
    for name, technique, string in recordings(archive, pickup, mic, kinds):
        if name in exclude:
            continue
        notes = transcribe(audio(archive, name), RATE, model, profile=profile)
        result = counts(technique, string, notes)
        classes[technique].update(result)
        total.update(result)
    if not total:
        raise ValueError("No matching clips in EG-IPT archive")
    result = dict(pickup=pickup, mic=mic, calibrated=calibrated, counts=total, classes=dict(sorted(classes.items())))
    for key in ("slide", "prebend"):
        n = total[key + "_reference"] + total[key + "_predicted"]
        result[key + "_f1"] = 2 * total[key + "_matches"] / n if n else None
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("data/EG-IPT.zip"))
    parser.add_argument("--model", type=Path, default=Path("runs/ensemble-electric.npz"))
    parser.add_argument("--pickup", choices=("couple", "bridge", "neck"), default="couple")
    parser.add_argument("--mic", choices=("DI", "dyn", "cond", "rib", "bucket", "room"), default="DI")
    parser.add_argument("--kinds", choices=KINDS, nargs="+", default=KINDS)
    parser.add_argument("--calibrated", action="store_true", help="Use six separate open staccato plucks")
    args = parser.parse_args()
    with ZipFile(args.archive) as archive:
        result = evaluate(archive, load_model(args.model), pickup=args.pickup, mic=args.mic, kinds=args.kinds,
                          calibrated=args.calibrated)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
