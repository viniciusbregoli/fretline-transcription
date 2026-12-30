"""Compare microphone pitch estimates with GuitarSet's per-string contours."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from .audio import detect
from .benchmark import recordings
from .pitch import track_pitch


def contours(data):
    return [track["data"] for track in data["annotations"] if track["namespace"] == "pitch_contour"]


def reference(contours, times):
    """Align each string to the closest annotation within 3 ms."""
    if not contours:
        raise ValueError("Missing pitch contours")
    aligned = np.zeros((len(contours), len(times)))
    for row, contour in zip(aligned, contours, strict=True):
        t = np.asarray(contour["time"])
        if not len(t):
            continue
        hz = np.array([v["frequency"] if v["voiced"] else 0 for v in contour["value"]])
        order = np.argsort(t)
        t, hz = t[order], hz[order]
        right = np.searchsorted(t, times).clip(max=len(t) - 1)
        left = (right - 1).clip(min=0)
        nearest = np.where(abs(t[left] - times) <= abs(t[right] - times), left, right)
        row[:] = np.where(abs(t[nearest] - times) <= 0.003, hz[nearest], 0)
    return (aligned > 0).sum(axis=0), aligned.max(axis=0)


def evaluate(root, player):
    counts = Counter()
    errors = []
    for _, samples, rate, labels in recordings(root, {player}, contours):
        events = detect(samples, rate)
        frames = list(track_pitch(samples, rate, events))
        times = np.array([p.time for p in frames])
        hz = np.array([p.hz or np.nan for p in frames])
        active, target = reference(labels, times)
        solo = active == 1
        error = abs(1200 * np.log2(hz[solo] / target[solo]))
        errors.extend(error[np.isfinite(error)])
        midi = np.array([events[p.event_index][1] if p.event_index is not None else np.nan for p in frames])
        held = 440 * 2 ** ((midi[solo] - 69) / 12)
        held_error = abs(1200 * np.log2(held / target[solo]))
        counts.update(tracks=1, solo=int(solo.sum()), tracked_solo=int(np.isfinite(error).sum()),
                      overlapping=int((active > 1).sum()),
                      unannotated=int((active == 0).sum()), within_10=int((error <= 10).sum()),
                      held_within_10=int((held_error <= 10).sum()), within_50=int((error <= 50).sum()),
                      held_within_50=int((held_error <= 50).sum()))
    if not counts["solo"]:
        raise ValueError("No single-string reference frames found")
    return {
        "player": player, "counts": dict(counts),
        "coverage": len(errors) / counts["solo"],
        "median_absolute_cents_when_voiced": float(np.median(errors)) if errors else None,
        "within_10_cents": counts["within_10"] / counts["solo"],
        "held_midi_within_10_cents": counts["held_within_10"] / counts["solo"],
        "within_50_cents": counts["within_50"] / counts["solo"],
        "held_midi_within_50_cents": counts["held_within_50"] / counts["solo"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--player", choices=["04", "05"], default="04")
    args = parser.parse_args()
    print(json.dumps(evaluate(args.data, args.player), indent=2))
