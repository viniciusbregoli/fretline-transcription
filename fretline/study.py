"""Make an offline study of five electric guitar notes from Guitar-TECHS."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from . import lead, player
from .network import load_model
from .samples import SOURCE, load_bank
from .spectrum import RATE
from .techs import recording

# The excerpts illustrate shapes we heard in development. The recording's
# category and the cut times never enter the transcription.
EXCERPTS = (
    ("P1", "Bendings", 245.51, 249.52),
    ("P1", "Vibrato", 199.86, 203.78),
    ("P1", "Bendings", 90.09, 93.37),
    ("P2", "Vibrato", 211.81, 215.68),
    ("P1", "Bendings", 221.90, 225.17),
)


def excerpts(root, model, selection=EXCERPTS):
    clips = {}
    for guitarist, name in dict.fromkeys((g, n) for g, n, _, _ in selection):
        audio = recording(root, guitarist, "micamp", name)
        # Keep the original phrase context for fingering and attack detection.
        notes = lead.transcribe(audio, RATE, model)
        for key in selection:
            g, n, start, stop = key
            if (g, n) != (guitarist, name):
                continue
            clip = audio[round(start * RATE):round(stop * RATE)].astype(float)
            if len(clip) < 1800 or not np.any(clip):
                raise ValueError(f"Missing audio in {guitarist} {name} at {start} seconds")
            clip[:240] *= np.linspace(0, 1, 240)
            clip[-1800:] *= np.linspace(1, 0, 1800)
            clip *= min(0.79 / np.max(abs(clip)), 0.075 / np.sqrt(np.mean(clip ** 2)))
            clips[key] = clip, [p for p in notes if start <= p.time < stop]

    parts, result = [], []
    offset = 0
    for key in selection:
        clip, notes = clips[key]
        start, stop = key[2:]
        parts.extend([clip, np.zeros(RATE // 5)])
        for note in notes:
            end = min(note.end, stop)
            result.append(replace(note, time=round(offset + note.time - start, 2),
                                  end=round(offset + end - start, 2),
                                  curve=note.curve[:round((end - note.time) * 100)]))
        offset += (len(clip) + RATE // 5) / RATE
    return np.concatenate(parts), result


def study(root, model, *, bank=None):
    samples, notes = excerpts(root, model)
    data = player.recording_data(samples, RATE, notes, "Bends and vibrato")
    data["source"] = "Guitar-TECHS · Electric guitar"
    data["credit"] = "Excerpts cut and leveled from the P1 and P2 amplifier recordings"
    if not bank or SOURCE not in bank["credit"]:
        data["credit"] += " · " + SOURCE
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--techs", type=Path, default=Path("data/techs"))
    parser.add_argument("--model", type=Path, default=Path("runs/neural.npz"))
    parser.add_argument("--samples", type=Path, help="Add a guitar built with fretline.samples")
    parser.add_argument("--output", type=Path, default=Path("runs/study.html"))
    args = parser.parse_args()
    model = load_model(args.model)
    bank = load_bank(args.samples) if args.samples else None
    data = study(args.techs, model, bank=bank)
    document = player.document(data, model, bank=bank)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x") as output:
        output.write(document)


if __name__ == "__main__":
    main()
