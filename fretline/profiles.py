"""Add string spacing examples to a model for recordings without explicit calibration."""

import argparse
from pathlib import Path

import numpy as np

from .calibrate import Profile, estimate
from .fingering import OPEN
from .inharmonicity import WINDOW, measure
from .network import load_model
from .samples import plucks
from .spectrum import HOP
from .techs import recording


def instrument(root, player):
    strings, values = [], []
    # Retain only the analysis window at each pick. Measure both signal paths
    # together so a weak partial on one pickup cannot obscure a whole string.
    stride = (WINDOW + HOP - 1) // HOP
    for source in ("directinput", "micamp"):
        audio = recording(root, player, source, "allsinglenotes")
        starts, pitches = [], []
        for string, fret, clip in plucks(audio):
            strings.append(string)
            pitches.append(OPEN[string - 1] + fret)
            starts.append(clip[:stride * HOP])
        frames = np.arange(len(starts)) * stride
        values.append(measure(np.concatenate(starts), frames, np.asarray(pitches)))
    return estimate(np.asarray(strings), np.vstack(values))


def attach(model, output, profiles):
    if len(profiles) < 2:
        raise ValueError("Provide at least two string profiles")
    load_model(model)
    with np.load(model, allow_pickle=False) as data:
        arrays = dict(data)
    if "string_profiles" in arrays:
        raise ValueError("This model already has string profiles")
    if "training_players" not in arrays:
        raise ValueError("Choose a model with training players recorded")
    players = set(arrays["training_players"])
    for profile in profiles:
        players.update(profile.training_players)
    arrays["training_players"] = sorted(players)
    arrays["string_profiles"] = np.array([p.stretch for p in profiles], dtype=float)
    output.parent.mkdir(exist_ok=True, parents=True)
    with output.open("xb") as file:
        np.savez(file, **arrays)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile", action="append", type=Path, default=[],
                        help="Include this measured profile. Repeat for different guitars.")
    parser.add_argument("--techs", type=Path, help="Measure the two Guitar-TECHS chromatic runs")
    args = parser.parse_args()
    if len(args.profile) < 2 and not args.techs:
        parser.error("Supply at least two profiles or a Guitar-TECHS directory")
    profiles = [Profile.load(path) for path in args.profile]
    if args.techs:
        profiles += [instrument(args.techs, player) for player in ("P1", "P2")]
    attach(args.model, args.output, profiles)


if __name__ == "__main__":
    main()
