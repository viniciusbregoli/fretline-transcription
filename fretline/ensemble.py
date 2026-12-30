"""Combine two guitar networks into one model with equal logit weights."""

import argparse
from pathlib import Path

import numpy as np

from .network import load_model


def combine(first, second, output):
    arrays = {}
    players = set()
    for path, prefix in ((first, ""), (second, "second_")):
        model = load_model(path)
        if model.second is not None:
            raise ValueError("Choose two individual networks")
        with np.load(path, allow_pickle=False) as data:
            if "training_players" not in data:
                raise ValueError("Both models must record their training players")
            players.update(data["training_players"])
        if model.string_profiles is not None:
            if "string_profiles" in arrays and not np.array_equal(arrays["string_profiles"], model.string_profiles):
                raise ValueError("Choose matching string profiles or attach them after combining the models")
            arrays["string_profiles"] = model.string_profiles
        arrays[prefix + "architecture"] = model.architecture
        for i, (weight, bias) in enumerate(model.layers):
            arrays[f"{prefix}weight{i}"] = weight
            arrays[f"{prefix}bias{i}"] = bias
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as target:
        np.savez(target, training_players=sorted(players), **arrays)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    combine(args.first, args.second, args.output)


if __name__ == "__main__":
    main()
