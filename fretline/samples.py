"""Build a playable electric guitar from the six chromatic runs in Guitar-TECHS."""

import argparse
import base64
from pathlib import Path

import numpy as np

from .fingering import OPEN
from .pitch import track_pitch
from .spectrum import RATE
from .techs import recording

FRETS = 23
NOTES = len(OPEN) * FRETS
SLOT = 4 * RATE
ATTACK = 3 * RATE // 5
PERIOD = 256
SOURCE = ("Guitar-TECHS by Hegel E. Pedroza Villalobos, Termeh Taheri, Wallace Abreu, "
          "Ryan Corey and Iran R. Roman · https://zenodo.org/records/14963133 · "
          "CC BY 4.0 · https://creativecommons.org/licenses/by/4.0/")


def plucks(samples):
    """Split one low-to-high run, frets 0 through 22 on each string."""
    if abs(len(samples) - NOTES * SLOT) > RATE // 2:
        raise ValueError("Expected 138 four-second notes, low E through high E")
    for i in range(NOTES):
        center = i * SLOT
        left = max(0, center - RATE // 5)
        frames = samples[left:center + RATE // 4].reshape(-1, 32)
        # The previous fret can still ring at the beat. The pick adds a short
        # burst of high frequencies, even when the total level barely changes.
        change = np.mean(np.diff(frames, axis=1) ** 2, axis=1)
        energy = np.mean(frames ** 2, axis=1)
        power = change + 0.15 ** 2 * energy
        before = np.convolve(np.pad(power, (15, 0)), np.ones(15) / 15, "valid")[:-1]
        after = np.convolve(np.pad(power, (0, 6)), np.ones(6) / 6, "valid")[:-1]
        distance = (left + np.arange(len(frames)) * 32 - center) / (RATE / 5)
        strongest = int(np.argmax((np.sqrt(after) - np.sqrt(before)) * (1 - 0.6 * distance ** 2)))
        onset = strongest
        floor = 0.08 ** 2 * energy[onset:onset + 15].max()
        while onset > max(0, strongest - 3) and energy[onset - 1] > floor:
            onset -= 1
        while onset < len(frames) - 2 and energy[onset] < floor:
            onset += 1
        start = max(0, left + 32 * (onset - 1))
        yield 6 - i // FRETS, i % FRETS, samples[start:start + 3 * RATE]


def tuned_attack(samples, midi):
    """Remove drift in the sample before adding the performer's pitch motion."""
    samples = samples[:ATTACK + RATE // 10].astype(np.float64)
    measured = track_pitch(samples, RATE, [(0, midi)])
    hz = np.array([frame.hz or np.nan for frame in measured])
    delta = 69 + 12 * np.log2(hz / 440) - midi
    usable = np.flatnonzero(abs(delta) <= 0.55)
    if len(usable) < 20:
        raise ValueError(f"Could not measure a sustained pluck at MIDI {midi}")
    filled = np.interp(np.arange(len(delta)), usable, delta[usable])
    smooth = np.convolve(np.pad(filled, 2, mode="edge"), np.ones(5) / 5, "valid")
    times = np.arange(len(samples))
    shift = np.interp(times, np.arange(len(delta)) * (RATE // 100), smooth)
    positions = np.cumsum(2 ** (shift / 12))
    attack = np.interp(np.arange(ATTACK), positions - positions[0], samples)
    attack -= attack.mean()
    attack[:16] *= np.linspace(0, 1, 16)
    return attack


def sustain(attack, midi):
    """Project the ringing string onto one period of its own harmonics."""
    hz = 440 * 2 ** ((midi - 69) / 12)
    # Fit the tail at exact multiples of the written pitch. The last part of
    # the attack fades into this cycle at matching phase, without a loop click.
    length = RATE // 5
    times = np.arange(-length, 0) * (hz / RATE)
    window = np.hanning(length)
    harmonics = np.arange(1, int(0.45 * RATE / hz) + 1)
    phase = 2j * np.pi * harmonics
    coefficients = (attack[-length:] * window) @ np.exp(-np.outer(times, phase))
    coefficients *= 2 / window.sum()
    cycle = (np.exp(np.outer(np.arange(PERIOD) / PERIOD, phase)) @ coefficients).real
    rms = np.sqrt(np.mean(cycle ** 2))
    if rms < 1e-9:
        raise ValueError(f"Missing sustain at MIDI {midi}")
    level = np.sqrt(np.mean(attack[-length:] ** 2))
    cycle *= min(3, level / rms)
    blend = np.sin(np.linspace(0, np.pi / 2, length)) ** 2
    tail = np.interp(times * PERIOD, np.arange(PERIOD), cycle, period=PERIOD)
    result = np.concatenate([attack, cycle])
    result[ATTACK - length:ATTACK] += blend * (tail - attack[-length:])
    rms = np.sqrt(np.mean(attack[:RATE // 8] ** 2))
    return result * min(0.13 / max(rms, 1e-8), 0.98 / np.max(abs(result)))


def soundbank(samples):
    rows = []
    for string, fret, wave in plucks(samples):
        midi = int(OPEN[string - 1]) + fret
        attack = tuned_attack(wave, midi)
        rows.append(sustain(attack, midi))
    return np.rint(np.stack(rows) * 32767).astype("<i2")


def load_bank(path):
    with np.load(path, allow_pickle=False) as bank:
        waves = bank["waves"]
        if waves.shape != (NOTES, ATTACK + PERIOD) or waves.dtype != np.dtype("<i2"):
            raise ValueError("Expected one 16-bit pluck for each string and fret")
        return dict(rate=RATE, attack=ATTACK, period=PERIOD, frets=FRETS,
                    credit=str(bank["credit"]), waves=base64.b64encode(waves.tobytes()).decode("ascii"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--techs", type=Path, default=Path("data/techs"))
    parser.add_argument("--guitarist", choices=["P1", "P2"], default="P1")
    parser.add_argument("--source", choices=["micamp", "directinput"], default="micamp")
    parser.add_argument("--output", type=Path, default=Path("runs/electric.npz"))
    args = parser.parse_args()
    samples = recording(args.techs, args.guitarist, args.source, "allsinglenotes")
    waves = soundbank(samples)
    credit = f"Electric samples · {args.guitarist} {args.source}, cut, tuned and looped from {SOURCE}"
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("xb") as target:
        np.savez(target, credit=credit, waves=waves)


if __name__ == "__main__":
    main()
