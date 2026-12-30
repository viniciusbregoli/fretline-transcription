"""Score bends against a second pluck with known pitch, including unisons."""

import argparse
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from . import double_stops, lead
from .benchmark import matching_pairs
from .curves import follow_bends, melody, string_pitch
from .expression_benchmark import EXERCISES, pluck
from .fingering import OPEN
from .network import load_model, predict
from .player import articulation
from .polyphony import TimedNote, decode
from .samples import plucks
from .spectrum import RATE, spectrum
from .techs import recording


@dataclass(frozen=True)
class Pick:
    time: float
    midi: int
    string: int | None = None


def examples(seed=38271):
    rng = np.random.default_rng(seed)
    for i, midi in enumerate((57, 62, 67, 72)):
        for interval in (-7, 5, 2):
            for delay in (0, 18):
                for exercise in (EXERCISES[0], *EXERCISES[4:]):
                    note, pitch = pluck(midi, exercise, i % 2 == 0, rng)
                    held, steady = pluck(midi + interval, EXERCISES[0], False, rng)
                    samples = np.pad(note, (delay * RATE // 100, 0))[:len(held)]
                    samples += held * rng.uniform(0.65, 1.55)
                    samples *= 0.8 / np.max(abs(samples))
                    picks = [Pick((20 + delay) / 100, midi), Pick(0.2, midi + interval)]
                    yield exercise[0], samples, picks, [pitch[:len(steady) - delay], steady]


def recorded_examples(root, selector, seed=287):
    """Mix isolated takes. Pitch references come from estimates before mixing."""
    for player, source, gesture in (("P1", "micamp", "Bendings"), ("P2", "directinput", "Bendings"),
                                    ("P1", "directinput", "Vibrato")):
        rng = np.random.default_rng(seed)
        bank = {(s, f): x for s, f, x in plucks(recording(root, player, source, "allsinglenotes"))}
        audio = recording(root, player, source, gesture)
        for j, note in enumerate(lead.transcribe(audio, RATE, selector)):
            size = min(250, round((note.end - note.time) * 100) - 5)
            if size < 70 or (gesture == "Bendings" and not 75 <= note.bend <= 350):
                continue
            if gesture == "Vibrato" and not note.vibrato:
                continue
            pitch = np.asarray(note.curve[:size], dtype=float)
            if len(pitch) < size or np.isfinite(pitch).mean() < .95:
                continue
            midi = note.midi + (-7, 5, 2)[j % 3]
            positions = [(s, midi - p) for s, p in enumerate(OPEN, 1)
                         if s != note.string and (s, midi - p) in bank]
            if not positions:
                continue
            string, fret = min(positions, key=lambda pos: abs(pos[1] - note.fret))
            delay = (j % 2) * 15
            frames = size + delay
            steady = bank[string, fret][:frames * 160].copy()
            onset = round(note.time * RATE)
            pre = min(onset, 320)
            voice = audio[onset - pre:onset + size * 160].copy()
            # Mix by attack energy so the result doesn't depend on the preamp gain.
            voice /= np.sqrt(np.mean(voice[:4800] ** 2))
            steady *= rng.uniform(.6, 1.2) / np.sqrt(np.mean(steady[:4800] ** 2))
            held = melody(steady, [TimedNote(0, midi, string, frames / 100)])[:frames]
            held[abs(held - midi) > .5] = np.nan
            mix = np.pad(steady, 3200)
            start = 3200 + delay * 160 - pre
            mix[start:start + len(voice)] += voice
            mix[-4100:-3200] *= np.linspace(1, 0, 900)
            mix = mix * .78 / np.max(abs(mix))
            picks = [Pick(.2 + delay / 100, note.midi, note.string), Pick(.2, midi, string)]
            yield f"{player}_{source}_{gesture}", mix, picks, [pitch, held]


def compare(picks, reference, notes, contours):
    """A mono mix has no string labels. Match by attack and pitch, then follow that string."""
    matched = dict(matching_pairs(picks, notes))
    counts = Counter(clips=1, predictions=len(notes), matches=len(matched),
                     exact_pair=int(len(matched) == len(notes) == 2))
    for role, pick, truth in zip(("first", "held"), picks, reference, strict=True):
        # Ignore the first and last 50 ms. Missed picks and early releases
        # must still cost frames, even when the same string is picked again.
        counts[role + "_frames"] = int(np.isfinite(truth[5:-5]).sum())
        if pick not in matched:
            continue
        note = matched[pick]
        start = round(100 * pick.time)
        values = contours[start:start + len(truth), note.string - 1].copy()
        values[:max(0, round(100 * note.time) - start)] = np.nan
        values[max(0, round(100 * note.end) - start):] = np.nan
        counts[role + "_within_10"] = int((abs(values[5:-5] - truth[5:-5]) <= 0.1).sum())
        curve = contours[round(100 * note.time):round(100 * note.end), note.string - 1]
        movement = articulation(note, curve, 0.01)
        counts[role + "_bends"] = int(bool(movement["bend"]))
        counts[role + "_vibratos"] = int(bool(movement["vibrato"]))
    return counts


def evaluate(model, cases):
    results = {}
    for name, samples, picks, truth in cases:
        logits = predict(spectrum(samples, RATE), model)
        for pairs in (False, True):
            notes = decode(logits, len(samples) / RATE, samples=samples, examples=model.string_profiles,
                           pairs=pairs)
            voice = melody(samples, notes)
            notes = follow_bends(samples, notes, voice)
            if pairs:
                notes = double_stops.follow(samples, notes)
            contours = string_pitch(samples, notes, voice)
            counts = compare(picks, truth, notes, contours)
            mode = results.setdefault("double_stops" if pairs else "standard", {})
            if name.endswith("Vibrato"):
                group = "recorded_vibrato"
            elif name.endswith("Bendings"):
                group = "recorded_bends"
            else:
                group = "controls" if name in ("plain", "wide") else "bends"
            for key in (name, group):
                mode.setdefault(key, Counter()).update(counts)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("runs/auto-electric.npz"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--techs", type=Path, help="Use mixes of recorded plucks from this Guitar-TECHS directory")
    parser.add_argument("--selector", type=Path, default=Path("runs/neural.npz"),
                        help="Identify gestures in isolated plucks before mixing")
    args = parser.parse_args()
    if args.techs:
        cases = recorded_examples(args.techs, load_model(args.selector), 287 if args.seed is None else args.seed)
    else:
        cases = examples(38271 if args.seed is None else args.seed)
    print(json.dumps(evaluate(load_model(args.model), cases), indent=2))


if __name__ == "__main__":
    main()
