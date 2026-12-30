"""Compare four ways to travel between A4 and B4 on the same electric guitar."""

import argparse
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from . import lead, player
from .calibrate import calibrate
from .curves import melody
from .egipt_benchmark import open_strings
from .fingering import Note
from .idmt_benchmark import audio
from .network import load_model
from .samples import load_bank
from .spectrum import RATE

SOURCE = ("EG-IPT by Marco Fiorini, Nicolas Brochec, Joakim Borg and Riccardo Pasini · "
          "https://zenodo.org/records/15205644 · CC BY 4.0 · https://creativecommons.org/licenses/by/4.0/")
CLIPS = ("bend-up-wholetone_120-08", "slide-wholetone_65-20",
         "bend-down-wholetone_123-08", "slide-wholetone_65-62")
HIGH_E = ("bend-up-halftone_139-02", "slide-halftone_48-10",
          "bend-down-halftone_157-02", "slide-halftone_48-76")
START, SLOT = .12, 1.25


def direct(archive, clip, string):
    kind = clip.split("-")[0]
    name = f"EG-IPT/HB-couple/DI/{kind}/HB-couple_{clip}_{string}s_DI.wav"
    signal = audio(archive, name)
    fade = RATE // 50
    if len(signal) < fade or not np.any(signal):
        raise ValueError(f"Empty or truncated guitar take in {name}")
    signal = signal * (.78 / np.max(abs(signal)))
    signal[-fade:] *= np.linspace(1, 0, fade)
    return signal


def ear_pairs(archive, take):
    # Keep each answer tied to a labelled recording, independent of later edits
    # or the detector's choice. Only the high E needs more embedded audio.
    pairs = []
    for string, high in ((2, 71), (1, 70)):
        for i, (first, last) in enumerate(((69, high), (high, 69))):
            voices = []
            for index in (2 * i, 2 * i + 1):
                if string == 2:
                    offset = round((START + index * SLOT) * RATE)
                    signal = take[offset:offset + round(SLOT * RATE)]
                    voice = dict(offset=offset, length=len(signal))
                else:
                    signal = direct(archive, HIGH_E[index], string)
                    voice = dict(audio=player.audio_uri(signal, RATE))
                pitch = melody(signal, [])
                # Omit edge windows that cross the pick or the artificial fade.
                stop = np.flatnonzero(abs(signal) > 1e-4)[-1] / (RATE // 100) - 4
                voice["curve"] = [round(float(m), 3) if 2 <= k < stop and 68.5 < m < high + .5 else None
                                  for k, m in enumerate(pitch)]
                voices.append(voice)
            pairs.append(dict(string=string, start=first, end=last, voices=voices))
    return pairs


def phrase(archive):
    signal = np.zeros(round((len(CLIPS) * SLOT + START + .02) * RATE), dtype=np.float32)
    for i, clip in enumerate(CLIPS):
        note = direct(archive, clip, 2)
        if len(note) > SLOT * RATE:
            raise ValueError(f"Take too long for two beats in {clip}")
        start = round((START + SLOT * i) * RATE)
        signal[start:start + len(note)] = note
    return signal


def study(archive, model):
    take = phrase(archive)
    opens, _ = open_strings(archive, "couple", "DI")
    profile = calibrate(opens, RATE)
    estimates = [lead.transcribe(take, RATE, model, profile=p) for p in (None, profile)]
    # File labels give the string. Fretted pitches were checked against each take.
    # The release starts on B4 while the hand stays on the A4 fret.
    reference = [Note(START + SLOT * i, pitch, 2) for i, pitch in enumerate((69, 69, 69, 71))]
    versions = ("Automatic", "Six open strings")
    tabs = []
    for name, notes in zip(versions, estimates, strict=True):
        data = player.recording_data(take, RATE, notes, "Two notes, four ways", reference, "EG-IPT · Direct")
        data.update(part=name, versions=versions, referenceName="EG-IPT",
                    grid=dict(bpm=96, beats=4, anchor=START),
                    credit="Four B string takes at 16 kHz, level matched, faded and spaced two beats apart. "
                           "Six separate open strings set the second tab’s calibration. "
                           "The ear exercise adds four high E takes with the same processing. " + SOURCE)
        tabs.append(data)
    first, second = tabs
    del second["audio"], second["peaks"]
    first["partner"] = second
    first["ear"] = ear_pairs(archive, take)
    return first


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("data/EG-IPT.zip"))
    parser.add_argument("--model", type=Path, default=Path("runs/ensemble-electric.npz"))
    parser.add_argument("--samples", type=Path, default=Path("runs/electric.npz"))
    parser.add_argument("--output", type=Path, default=Path("runs/two-notes.html"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output path")
    model = load_model(args.model)
    with ZipFile(args.archive) as archive:
        data = study(archive, model)
    html = player.document(data, model, bank=load_bank(args.samples))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as output:
        output.write(html)


if __name__ == "__main__":
    main()
