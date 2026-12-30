"""Export a local, self-contained rehearsal player for a guitar recording."""

import argparse
import base64
import io
import json
from pathlib import Path
import wave
from zipfile import ZipFile

import numpy as np

from .audio import read_audio
from .benchmark import annotations
from .midi import performance
from .motion import motion
from .phrase import decode, load_model
from .pitch import track_pitch


def audio_uri(samples, rate):
    stream = io.BytesIO()
    with wave.open(stream, "wb") as wav:
        wav.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        wav.writeframes((np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes())
    return "data:audio/wav;base64," + base64.b64encode(stream.getvalue()).decode("ascii")


def analyze(samples, rate, notes):
    hop = round(0.01 * rate) / rate
    frames = list(track_pitch(samples, rate, [(n.time, n.midi) for n in notes]))
    pitch = [round(float(69 + 12 * np.log2(p.hz / 440)), 3) if p.hz else None for p in frames]
    attacks = []
    for i, n in enumerate(notes):
        start = round(n.time / hop)
        end = round(notes[i + 1].time / hop) if i + 1 < len(notes) else len(frames)
        cents = [100 * (m - n.midi) if m is not None else np.nan for m in pitch[start + 2:end - 1]]
        bend, vibrato = motion(cents, hop)
        attacks.append(dict(t=n.time, midi=n.midi, string=n.string, fret=n.fret, bend=bend, vibrato=vibrato))
    peaks = [round(float(np.max(np.abs(chunk))), 4) for chunk in np.array_split(samples, min(1600, len(samples)))]
    return dict(notes=attacks, pitch=pitch, hop=hop, duration=len(samples) / rate, peaks=peaks)


def compare(notes, reference):
    """Pair each pitch with its earliest unused reference onset within 50 ms."""
    remaining = list(reference)
    pairs = []
    for note in notes:
        match = next((n for n in remaining
                      if n.midi == note.midi and abs(note.time - n.time) <= 0.050000001), None)
        if match:
            remaining.remove(match)
        pairs.append(dict(string=match.string, fret=match.fret) if match else None)
    return pairs


def render(samples, rate, notes, title, reference=None, source=None):
    if not notes:
        raise ValueError("No guitar notes detected")
    data = analyze(samples, rate, notes)
    data.update(title=title, audio=audio_uri(samples, rate),
                midi=base64.b64encode(performance(data)).decode("ascii"))
    if reference is not None:
        data.update(reference=compare(notes, reference), source=source)
    template = Path(__file__).with_name("player.html").read_text()
    template = template.replace("__FINGERING_EDITOR__", Path(__file__).with_name("editor.js").read_text())
    return template.replace("__RECORDING__", json.dumps(data, allow_nan=False).replace("<", "\\u003c"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    input_file = parser.add_mutually_exclusive_group(required=True)
    input_file.add_argument("wav", type=Path, nargs="?")
    input_file.add_argument("--guitarset", help="Track stem such as 04_BN3-119-G")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--model", type=Path, default=Path("runs/phrase.npz"))
    parser.add_argument("--output", type=Path, default=Path("runs/player.html"))
    parser.add_argument("--title")
    args = parser.parse_args()
    source = reference = None
    if args.guitarset:
        stem = args.guitarset + "_solo"
        with ZipFile(args.data / "audio_mono-mic.zip") as audio:
            samples, rate = read_audio(io.BytesIO(audio.read(stem + "_mic.wav")))
        with ZipFile(args.data / "annotation.zip") as labels:
            reference = annotations(json.loads(labels.read(stem + ".jams")))
        source = "GuitarSet v1.1.0 · " + args.guitarset
    else:
        samples, rate = read_audio(str(args.wav))
    notes = decode(samples, rate, load_model(args.model))
    html = render(samples, rate, notes, args.title or args.guitarset or args.wav.stem, reference, source)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x") as output:
        output.write(html)


if __name__ == "__main__":
    main()
