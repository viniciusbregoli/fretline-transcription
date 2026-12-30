"""Contrast short bends and vibrato with other motions at the same pitches and durations."""

import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path

import numpy as np

from . import lead
from .curves import HOP, melody
from .expression_benchmark import waveform
from .fingering import OPEN
from .network import load_model
from .polyphony import TimedNote
from .spectrum import RATE

EXAMPLES = ("bend", "release", "slide", "jump", "pick", "vibrato")
PULSES = ("steady", "growing", "tremolo", "trill", "single", "beating")


def render(kind, midi, steps, duration, saturated, rng):
    detuning = rng.uniform(-.12, .22)
    t = np.arange(round(duration * RATE)) / RATE
    width = min(.16, .45 * duration)
    start = min(.08, .22 * duration)
    rise = .5 - .5 * np.cos(np.pi * np.clip((t - start) / width, 0, 1))
    movement = steps * rise
    if kind == "release":
        hold = start + width + .05 * duration
        phase = np.clip((t - hold) / (duration - hold), 0, 1)
        movement -= steps * (.5 - .5 * np.cos(np.pi * phase))
    elif kind == "slide":
        movement = np.rint(movement)
    elif kind == "jump":
        movement = steps * (rise > .5)
    elif kind == "vibrato":
        movement = .28 * np.sin(2 * np.pi * 7 * t)
    elif kind == "pick":
        movement = np.zeros_like(t)

    frequency = 440 * 2 ** ((movement + detuning + midi - 69) / 12)
    x = waveform(t, frequency, rng)
    if kind == "pick":
        cut = round((start + .5 * width) * RATE)
        frequency[cut:] *= 2 ** (steps / 12)
        x[cut:] = waveform(t[:-cut], frequency[cut:], rng)
    if saturated:
        x = np.tanh(2 * x)
    x *= np.clip((duration - t) / .016, 0, 1)
    x = np.pad(.6 * x / abs(x).max(), RATE // 10)
    return x + rng.normal(0, .0015, len(x)), 69 + 12 * np.log2(frequency[::HOP] / 440)


def pluck(kind, midi, steps, duration, saturated, rng):
    return render(kind, midi, steps, duration, saturated, rng)[0]


def measure_motion(counts, truth, steps, note):
    # Omit the 20 ms at each edge where half the pitch window is silent.
    # A missed pick or a truncated release still costs every missing frame.
    counts["frames"] += len(truth) - 4
    if note is None:
        return
    counts["height_error_cents"] += abs((note.prebend or note.bend) - 100 * steps)
    for index, target in enumerate(truth[2:-2], start=2):
        frame = 10 + index - round(note.time * 100)
        if 0 <= frame < len(note.curve) and note.curve[frame] is not None:
            counts["tracked"] += 1
            counts["within_5_cents"] += int(abs(note.curve[frame] - target) <= .05)


def evaluate(seed, model=None, *, offset=0, pitches=(45, 52, 59, 62, 68, 76)):
    results = {}
    for kind in EXAMPLES:
        rng = np.random.default_rng(seed)
        counts = Counter()
        for midi, steps, duration, saturated in product(pitches, (1, 2, 3), (.16, .21, .26, .32, .48), (False, True)):
            x, truth = render(kind, midi, steps, duration, saturated, rng)
            if model is None:
                # Propose a single pick even for the controls. The detector
                # must reject steps without help from a second onset.
                string = int(np.flatnonzero((OPEN < midi) & (midi + 3 - OPEN <= 22))[0]) + 1
                picks = [TimedNote(.1, midi + offset, string, .1 + duration)]
                notes = lead.track(x, picks, melody(x, picks))
            else:
                notes = lead.transcribe(x, RATE, model)
            markers = [n for n in notes if n.bend]
            hits = [n for n in markers if n.midi == midi and abs(n.time - .1) <= .050000001]
            counts.update(clips=1, markers=len(markers))
            if kind in ("bend", "release"):
                counts["matches"] += int(bool(hits))
                counts["within_20"] += int(bool(hits) and abs(hits[0].bend - 100 * steps) <= 20)
                measure_motion(counts, truth, steps, hits[0] if hits else None)
        results[kind] = counts
    return results


def tension_note(kind, midi, steps, duration, gain, delay, rng):
    t = np.arange(round(RATE * (.61 + delay + duration))) / RATE
    progress = np.clip((t - delay) / duration, 0, 1)
    shift = steps * (.5 + .5 * np.cos(np.pi * progress))
    if kind == "slide":
        shift = np.round(steps * (1 - progress))
    elif kind == "bend":
        shift *= np.clip((t - .03) / (delay * .7), 0, 1)
    elif kind == "vibrato":
        shift = .7 * np.cos(2 * np.pi * t * 5)
    elif kind == "pick":
        shift[:] = steps
    hz = 440 * 2 ** ((midi + shift - 69) / 12)
    x = waveform(t, hz, rng)
    attack = round((delay + duration / 2) * RATE)
    if kind == "pick":
        x[attack:] = waveform(t[:-attack], hz[attack:] * 2 ** (-steps / 12), rng)
    x = np.pad(.55 * np.tanh(gain * x), RATE // 10)
    mid = round(.1 + attack / RATE, 2)
    high = midi + (0 if kind == "bend" else 1 if kind == "vibrato" else steps)
    string = int(np.flatnonzero((midi >= OPEN) & (midi + steps <= OPEN + 22))[0]) + 1
    # Offer a spurious second pick partway through every release.
    notes = [TimedNote(.1, high, string, mid), TimedNote(mid, midi, string, .1 + len(t) / RATE)]
    return x, notes, midi + shift[::HOP]


def prebends(seed, model=None):
    results = {}
    for kind in ("prebend", "slide", "pick", "bend", "vibrato"):
        counts = Counter()
        cases = product((43, 53, 61, 69, 76), (1, 2, 3), (.11, .15, .22, .35, .48), (1, 3), (.15, .32))
        for i, case in enumerate(cases):
            midi, steps = case[:2]
            x, picks, truth = tension_note(kind, *case, np.random.default_rng(seed + i))
            notes = lead.track(x, picks, melody(x, picks)) if model is None else lead.transcribe(x, RATE, model)
            counts.update(clips=1, markers=sum(bool(n.prebend) for n in notes))
            if kind != "prebend":
                continue
            hit = (len(notes) == 1 and notes[0].prebend and notes[0].midi == midi
                   and abs(notes[0].time - .1) <= .050000001)
            counts["one_pick"] += int(hit)
            counts["within_10"] += int(hit and abs(notes[0].prebend - 100 * steps) < 10)
            measure_motion(counts, truth, steps, notes[0] if hit else None)
        results[kind] = counts
    return results


def pulse_train(kind, midi, rate, depth, phase, saturated, rng):
    duration = rng.uniform(1.9, 2.35) / rate
    t = np.arange(round(duration * RATE)) / RATE
    pulse = np.sin(2 * np.pi * rate * t + phase)
    if kind == "steady":
        motion = depth * pulse
    elif kind == "growing":
        motion = depth * pulse * np.minimum(1.4, .15 + 1.7 * t / duration)
    elif kind == "trill":
        motion = (pulse > 0).astype(float)
    elif kind == "single":
        motion = depth * (1 - np.cos(2 * np.pi * t / duration))
    else:
        motion = np.zeros_like(t)

    frequency = 440 * 2 ** ((midi - 69 + motion + rng.uniform(-.15, .15)) / 12)
    x = waveform(t, frequency, rng)
    if kind == "tremolo":
        x *= 1 + .88 * pulse
    elif kind == "beating":
        x += waveform(t, frequency + rate, rng) * depth * 1.7
    if saturated:
        x = np.tanh(2 * x)
    x *= np.clip((duration - t) / .016, 0, 1)
    x = np.pad(.6 * x / abs(x).max(), RATE // 10)
    x += rng.normal(0, rng.uniform(.0004, .007), len(x))
    if rng.random() < .5:
        lag = rng.integers(150, 820)
        x[lag:] += rng.uniform(.07, .2) * x[:-lag]
    return x, duration


def pulses(seed, model=None, trials=256):
    results = {kind: Counter() for kind in PULSES}
    rng = np.random.default_rng(seed)
    for trial in range(trials):
        midi = int(rng.integers(44, 81))
        rate, depth = rng.uniform(4, 8.2), rng.uniform(.11, .43)
        phase, sound = rng.uniform(0, np.pi * 2), rng.integers(2 ** 32)
        for kind, counts in results.items():
            x, duration = pulse_train(kind, midi, rate, depth, phase, trial % 2, np.random.default_rng(sound))
            if model is None:
                string = int(np.flatnonzero((OPEN < midi) & (midi - OPEN <= 22))[0]) + 1
                picks = [TimedNote(.1, midi, string, .1 + duration)]
                notes = lead.track(x, picks, melody(x, picks))
            else:
                notes = lead.transcribe(x, RATE, model)
            markers = [n for n in notes if n.vibrato]
            counts.update(clips=1, markers=len(markers))
            if kind in ("steady", "growing"):
                hits = [n for n in markers if n.midi == midi and abs(n.time - .1) <= .050000001]
                counts["matches"] += int(bool(hits))
                if hits:
                    counts["rate_error_hz"] += abs(hits[0].vibrato - rate)
                    if kind == "steady":
                        counts["depth_error_cents"] += abs(hits[0].depth - depth * 100)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=446)
    motion = parser.add_mutually_exclusive_group()
    motion.add_argument("--vibrato", action="store_true", help="Test short repeated pitch motion")
    motion.add_argument("--prebends", action="store_true", help="Test pre-bent notes against other descents")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--model", type=Path, help="Run from audio instead of supplying a pick")
    source.add_argument("--high", action="store_true", help="Propose a pitch one semitone too high")
    args = parser.parse_args()
    if args.high and (args.vibrato or args.prebends):
        parser.error("--high is only available for upward bends")
    model = load_model(args.model) if args.model else None
    if args.prebends:
        result = prebends(args.seed, model)
    elif args.vibrato:
        result = pulses(args.seed, model)
    else:
        result = evaluate(args.seed, model, offset=int(args.high))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
