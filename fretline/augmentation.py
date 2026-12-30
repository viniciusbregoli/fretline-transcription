"""Render electric training phrases from annotated rhythms and isolated plucks."""

from dataclasses import replace
from itertools import groupby
import json
from zipfile import ZipFile

import numpy as np

from .fingering import OPEN
from .samples import FRETS, plucks
from .spectrum import RATE
from .techs import recording

SOURCES = (("P1", "directinput"), ("P1", "micamp"), ("P2", "directinput"), ("P2", "micamp"))


def bank(samples):
    tones = {}
    for string, fret, clip in plucks(samples):
        level = np.sqrt(np.mean(clip[:round(0.12 * RATE)] ** 2))
        if level < 1e-6:
            raise ValueError(f"Silent pluck on string {string}, fret {fret}")
        tones[string, fret] = clip / level
    return tones


def transpose(notes, rng):
    """Move each phrase as a unit so a chord retains its shape."""
    factor = rng.uniform(0.88, 1.12)
    for _, phrase in groupby(notes, key=lambda n: int(n.time * factor / 4)):
        chord = list(phrase)
        frets = [n.fret for n in chord]
        shift = int(rng.integers(-min(frets), FRETS - max(frets)))
        for n in chord:
            yield replace(n, time=n.time * factor, end=n.end * factor, midi=n.midi + shift)


def render(notes, tones, rng):
    """Prevent overlapping notes on one string, including after a change in tempo."""
    end = round((max(n.end for n in notes) + 0.25) * RATE)
    audio = np.zeros(end, dtype=np.float32)
    free = [end] * len(OPEN)
    labels = []
    for note in reversed(notes):
        start = round(note.time * RATE)
        clip = tones[note.string, note.fret]
        stop = min(free[note.string - 1], round(note.end * RATE), start + len(clip))
        if stop - start < round(0.045 * RATE):
            continue
        free[note.string - 1] = start
        sound = clip[:stop - start] * np.float32(np.exp(rng.normal(0, 0.36)))
        fall = min(len(sound) // 2, round(RATE * rng.uniform(0.012, 0.038)))
        sound[:16] *= np.linspace(0, 1, 16)
        sound[-fall:] *= np.cos(np.linspace(0, np.pi / 2, fall)) ** 2
        audio[start:stop] += sound
        labels.append(replace(note, time=start / RATE, end=stop / RATE))
    if rng.random() < 0.2:
        audio = np.tanh(audio * rng.uniform(0.25, 1.0))
    return audio, labels[::-1]


def phrases(root, techs, players, parse):
    rng = np.random.default_rng(136)
    with ZipFile(root / "annotation.zip") as labels:
        files = sorted(p for p in labels.namelist()
                       if p[:2] in players and p.endswith(("_solo.jams", "_comp.jams")))
        rng.shuffle(files)
        # Match the mix to the amount of real audio in each training fold.
        count = round(len(files) * 0.36 / len(SOURCES))
        if not count:
            raise ValueError("Too few guitar recordings for electric augmentation")
        for i, (guitarist, source) in enumerate(SOURCES):
            tones = bank(recording(techs, guitarist, source, "allsinglenotes"))
            for path in files[i * count:(i + 1) * count]:
                notes = parse(json.loads(labels.read(path)))
                if notes:
                    yield render(list(transpose(notes, rng)), tones, rng)
