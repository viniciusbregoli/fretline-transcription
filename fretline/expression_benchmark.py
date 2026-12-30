"""Measure expressive pitch on controlled plucks and count markers on Guitar-TECHS."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from . import lead, player, polyphony
from .curves import HOP, melody
from .fingering import OPEN
from .network import load_model
from .spectrum import RATE
from .techs import recording

# Name, bend height in cents, vibrato rate, half swing in cents, release.
EXERCISES = [
    ("plain", 0, 0, 0, False), ("drift", 0, 0, 0, False),
    ("slow", 0, 1.2, 8, False), ("subtle", 0, 4, 9, False), ("wide", 0, 6, 30, False),
    ("semitone", 100, 0, 0, True), ("whole", 200, 0, 0, False), ("combined", 200, 5.5, 22, True),
]


def waveform(time, frequency, rng):
    phase = 2 * np.pi * np.cumsum(frequency) / RATE
    samples = np.zeros_like(time)
    for harmonic in range(1, 11):
        if harmonic * frequency.max() > RATE * 0.46:
            break
        wave = np.sin(phase * harmonic + rng.random() * 2 * np.pi)
        samples += wave * np.exp(-time * (0.68 + 0.12 * harmonic)) / harmonic
    samples *= 1 - np.exp(-time * 900)
    samples += rng.standard_normal(len(samples)) * np.exp(-time * 70) * 0.024
    return samples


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
    samples = waveform(time, frequency, rng)
    if saturated:
        samples = np.tanh(2 * samples)
    samples = np.pad(0.75 * samples / abs(samples).max(), RATE // 5)
    samples += rng.standard_normal(len(samples)) * 0.0003
    return samples, midi + cents[::160] / 100


def transition(midi, steps, kind, width, saturated, rng):
    time = np.arange(round(1.2 * RATE)) / RATE
    movement = steps * np.clip((time - .4) / width + .5, 0, 1)
    if kind == "slide":
        movement = np.rint(movement)
    elif kind == "change":
        movement = steps * (time >= .4)
    elif kind in ("pick", "overlap"):
        movement = np.zeros_like(time)
    samples = waveform(time, 440 * 2 ** ((midi + movement - 69) / 12), rng)
    if kind in ("pick", "overlap"):
        cut = round(.4 * RATE)
        if kind == "pick":
            samples[cut:] = 0
        other, _ = pluck(midi + steps, EXERCISES[0], False, rng)
        start = RATE // 5
        samples[cut:] += 2 * other[start:start + len(samples) - cut]
    if saturated:
        samples = np.tanh(2 * samples)
    samples = np.pad(.75 * samples / abs(samples).max(), RATE // 10)
    return samples + rng.standard_normal(len(samples)) * .0003


TRANSITIONS = ("bend", "slide", "pick", "change", "overlap")


def boundary_trial(samples, midi, steps, frame, kind, counts):
    string = int(np.flatnonzero((OPEN <= midi) & (midi + steps - OPEN <= 22))[0]) + 1
    events = [polyphony.TimedNote(.1, midi, string, frame / 100),
              polyphony.TimedNote(frame / 100, midi + steps, string, 1.3)]
    pitch = melody(samples, events)
    level = np.sqrt(np.mean(samples.reshape(-1, HOP) ** 2, axis=1))
    join = lead.rising_bend(samples, pitch, level, (10, midi, string), frame, midi + steps)
    counts.update(candidates=1, merged=int(join))
    if kind == "bend":
        notes = lead.track(samples, events, pitch)
        if (len(notes) == 1 and notes[0].midi == midi and notes[0].end > 1.2
                and abs(notes[0].bend - steps * 100) <= 10):
            counts["complete"] += 1


def boundaries(pitches=(44, 50, 55, 60, 64, 69, 76, 82)):
    """Give the lead tracker a second candidate at every transition."""
    rng = np.random.default_rng(39044)
    totals = {name: Counter() for name in TRANSITIONS}
    for midi in pitches:
        for steps in (1, 2, 3):
            for saturated in (False, True):
                for kind, counts in totals.items():
                    for width in (.12, .18, .26):
                        samples = transition(midi, steps, kind, width, saturated, rng)
                        boundary_trial(samples, midi, steps, 50, kind, counts)
    return totals


def shifted_boundaries(trials=180):
    """Repeat with off-center attack proposals and three delayed reflections."""
    rng = np.random.default_rng(8342)
    totals = {}
    for mode in ("dry", "room"):
        totals[mode] = {name: Counter() for name in TRANSITIONS}
        for kind, counts in totals[mode].items():
            for i in range(trials):
                midi, steps = int(rng.integers(42, 83)), int(rng.integers(1, 4))
                frame = 50 + int(rng.integers(-2, 3))
                width = rng.uniform(.105, .285)
                samples = transition(midi, steps, kind, width, bool(i % 2), rng)
                if mode == "room":
                    dry = samples.copy()
                    for low, high, gain in [(59, 130, .12), (155, 302, -.06), (569, 703, .08)]:
                        delay = rng.integers(low, high)
                        samples[delay:] += gain * dry[:-delay]
                    samples += rng.standard_normal(len(samples)) * .0025
                boundary_trial(samples, midi, steps, frame, kind, counts)
    return totals


def predictions(samples, model):
    notes, mono, pitch = polyphony.analyze(samples, RATE, model)
    solo = lead.track(mono, notes, pitch, examples=getattr(model, "string_profiles", None))
    for mode, events in [("standard", notes), ("lead", solo)]:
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
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--techs", type=Path, help="Directory containing the local Guitar-TECHS ZIP files")
    source.add_argument("--boundaries", choices=("aligned", "shifted"), nargs="?", const="aligned",
                        help="Test proposed attacks inside pitch changes")
    args = parser.parse_args()
    if args.boundaries:
        print(json.dumps(shifted_boundaries() if args.boundaries == "shifted" else boundaries(), indent=2))
        return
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
