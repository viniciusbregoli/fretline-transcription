"""Train and evaluate the two-stage attack and string models."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from .audio import detect, features
from .benchmark import matches, recordings
from .phrase import Forest, decode, load_model, proposals
from .pitch import track_pitch


def fit(rows, labels, classes):
    from sklearn.ensemble import ExtraTreesClassifier

    model = ExtraTreesClassifier(n_estimators=64, max_depth=64, random_state=1).fit(rows, labels)
    if list(model.classes_) != list(classes):
        raise ValueError("Training data must cover every class")
    trees = [estimator.tree_ for estimator in model.estimators_]
    roots = np.cumsum([0] + [tree.node_count for tree in trees[:-1]])

    def children(side):
        parts = []
        for root, tree in zip(roots, trees, strict=True):
            child = getattr(tree, side)
            parts.append(np.where(child < 0, -1, root + child))
        return np.concatenate(parts).astype(np.int32)

    probabilities = np.concatenate([tree.value[:, 0] for tree in trees])
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    forest = Forest(roots, np.concatenate([tree.feature for tree in trees]).astype(np.int32),
                    np.concatenate([tree.threshold for tree in trees]),
                    children("children_left"), children("children_right"), probabilities.astype(np.float32))
    np.testing.assert_allclose(forest.predict(rows[:256]), model.predict_proba(rows[:256]), atol=1e-6)
    return forest


def train(root, path):
    attacks, valid, timbre, strings = [], [], [], []
    for _, samples, rate, truth in recordings(root, {"00", "01", "02", "03"}):
        events = detect(samples, rate)
        frames = list(track_pitch(samples, rate, events))
        for (time, midi), row, _ in proposals(samples, rate, events, frames):
            attacks.append(row)
            valid.append(int(any(n.midi == midi and abs(n.time - time) <= 0.045 for n in truth)))
        for note in truth:
            timbre.append(features(samples, rate, note.time, note.midi))
            strings.append(note.string)
    models = {"attack": fit(attacks, valid, range(2)), "string": fit(timbre, strings, range(1, 7))}
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("wb") as output:
        np.savez_compressed(output, **{f"{name}_{key}": value for name, model in models.items()
                                      for key, value in vars(model).items()})


def evaluate(root, player, model):
    totals = Counter()
    for _, samples, rate, truth in recordings(root, {player}):
        notes = decode(samples, rate, model)
        totals.update(tracks=1, reference=len(truth), predicted=len(notes),
                      pitches=matches(truth, notes), tabs=matches(truth, notes, tab=True))
    if not totals["reference"]:
        raise ValueError("No evaluation notes found")
    denom = totals["reference"] + totals["predicted"]
    return {"player": player, "counts": dict(totals), "note_f1": 2 * totals["pitches"] / denom,
            "tab_f1": 2 * totals["tabs"] / denom}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--player", choices=["04", "05"], default="04")
    parser.add_argument("--model", type=Path, default=Path("runs/phrase.npz"))
    parser.add_argument("--train", action="store_true")
    args = parser.parse_args()
    if args.train:
        train(args.data, args.model)
    print(json.dumps(evaluate(args.data, args.player, load_model(args.model)), indent=2))
