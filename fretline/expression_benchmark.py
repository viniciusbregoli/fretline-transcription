"""Measure expressive pitch on controlled plucks and count markers on Guitar-TECHS."""

import argparse
from collections import Counter
import io
import json
from pathlib import Path
import warnings
from zipfile import ZipFile

import numpy as np

from . import lead, player, polyphony
from .network import load_model
from .spectrum import RATE, resample

# Name, bend height in cents, vibrato rate, half swing in cents, release.
EXERCISES = [
    ("plain", 0, 0, 0, False), ("drift", 0, 0, 0, False),
    ("slow", 0, 1.2, 8, False), ("subtle", 0, 4, 9, False), ("wide", 0, 6, 30, False),
    ("semitone", 100, 0, 0, True), ("whole", 200, 0, 0, False), ("combined", 200, 5.5, 22, True),
]


def pluck(midi, exercise, saturated, rng):
    name, bend, rate, depth, release = exercise
    time = np.arange(RATE * 3) / RATE
    shape = np.clip((time - 0.25) / 0.32, 0, 1)
    if release:
        shape -= np.clip((time - 2.15) / 0.38, 0, 1)
    cents = bend * shape + depth * np.sin(2 * np.pi * rate * time + np.pi / 6)
    if name == "drift":
        cents += 24 * np.exp(-time)
    frequency = 440 * 2 ** ((midi - 69 + cents / 100) / 12)
    phase = 2 * np.pi * np.cumsum(frequency) / RATE
    samples = np.zeros_like(time)
    for harmonic in range(1, 11):
        if harmonic * frequency.max() > RATE * 0.46:
            break
        wave = np.sin(phase * harmonic + rng.random() * 2 * np.pi)
        samples += wave * np.exp(-time * (0.68 + 0.12 * harmonic)) / harmonic
    samples *= 1 - np.exp(-time * 900)
    samples += rng.standard_normal(len(samples)) * np.exp(-time * 70) * 0.024
    if saturated:
        samples = np.tanh(2 * samples)
    samples = np.pad(0.75 * samples / abs(samples).max(), RATE // 5)
    samples += rng.standard_normal(len(samples)) * 0.0003
    return samples, midi + cents[::160] / 100


def predictions(samples, model):
    notes, mono, pitch = polyphony.analyze(samples, RATE, model)
    for mode, events in [("standard", notes), ("lead", lead.track(mono, notes, pitch))]:
        yield mode, player.analyze(samples, RATE, events)["notes"] if events else []


def score(midi, exercise, truth, notes):
    """Allow one matching pick per pluck and count every extra marker."""
    matched = [n for n in notes if abs(n["t"] - 0.2) <= 0.050000001 and n["midi"] == midi]
    counts = Counter(examples=1, attacks=len(notes), matches=int(bool(matched)))
    for key, expected in [("bend", exercise[1]), ("vibrato", exercise[2])]:
        counts[key + "_expected"] = int(expected > 0)
        counts[key + "_detected"] = sum(bool(n[key]) for n in notes)
        found = next((n[key] for n in matched if n[key]), None)
        if expected and found:
            counts[key + "_matches"] = 1
            counts[key + "_absolute_error"] = abs(found - expected)

    predicted = np.full_like(truth, np.nan)
    active = np.zeros(len(truth))
    for note in notes:
        start = round(note["t"] * 100) - 20
        curve = note["curve"]
        first, stop = max(0, start), min(start + len(curve), len(truth))
        if first < stop:
            predicted[first:stop] = curve[first - start:stop - start]
            active[first:stop] += 1
    # Skip the attack and cut but keep missing and ambiguous frames in the denominator.
    cents = abs(predicted - truth) * 100
    counts["frames"] = len(truth) - 10
    counts["within_10"] = int(((active == 1) & (cents <= 10))[5:-5].sum())
    return counts


def controlled(model):
    rng = np.random.default_rng(547920)
    totals = {"standard": Counter(), "lead": Counter()}
    for saturated in [False, True]:
        for midi in [44, 50, 55, 60, 64, 69, 76, 82]:
            for exercise in EXERCISES:
                samples, truth = pluck(midi, exercise, saturated, rng)
                for mode, notes in predictions(samples, model):
                    totals[mode].update(score(midi, exercise, truth, notes))
    return totals


def recording(root, guitarist, source, name):
    from scipy.io import wavfile

    group = "singlenotes" if name == "allsinglenotes" else "techniques"
    stem = f"{guitarist}_{group}"
    with ZipFile(root / (stem + ".zip")) as archive, warnings.catch_warnings():
        warnings.filterwarnings("ignore", "Chunk \\(non-data\\) not understood", wavfile.WavFileWarning)
        path = f"{stem}/audio/{source}/{source}_{name}.wav"
        rate, samples = wavfile.read(io.BytesIO(archive.read(path)))
    if samples.dtype.kind == "i":
        samples = samples.astype(np.float32) / float(-np.iinfo(samples.dtype).min)
    if samples.ndim == 2:
        samples = samples.mean(axis=1)
    return resample(samples, rate)


def markers(samples, model):
    """These exercises have technique labels per take, without continuous pitch targets."""
    result = {}
    for mode, notes in predictions(samples, model):
        covered = np.zeros((len(samples) + 159) // 160, dtype=bool)
        for n in notes:
            first = round(n["t"] * 100)
            voiced = [value is not None for value in n["curve"]]
            covered[first:first + len(voiced)] |= voiced
        result[mode] = dict(notes=len(notes), voiced_seconds=int(covered.sum()) / 100,
                            bend=sum(bool(n["bend"]) for n in notes),
                            vibrato=sum(bool(n["vibrato"]) for n in notes))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("runs/neural.npz"))
    parser.add_argument("--techs", type=Path, help="Directory containing the local Guitar-TECHS ZIP files")
    args = parser.parse_args()
    model = load_model(args.model)
    if not args.techs:
        print(json.dumps(controlled(model), indent=2))
        return
    for guitarist in ["P1", "P2"]:
        for source in ["micamp", "directinput"]:
            for name in ["Vibrato", "Bendings", "PalmMute", "allsinglenotes"]:
                samples = recording(args.techs, guitarist, source, name)
                print(json.dumps(dict(guitarist=guitarist, source=source, name=name,
                                      **markers(samples, model))), flush=True)


if __name__ == "__main__":
    main()
