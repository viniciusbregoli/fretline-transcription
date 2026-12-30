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
from .curves import melody, string_pitch
from .lead import LeadNote, vibrato as cycles
from .midi import performance
from .motion import motion
from .phrase import decode, load_model
from .pitch import track_pitch
from .polyphony import TimedNote
from .spectrum import resample


def audio_uri(samples, rate):
    stream = io.BytesIO()
    with wave.open(stream, "wb") as wav:
        wav.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        wav.writeframes((np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes())
    return "data:audio/wav;base64," + base64.b64encode(stream.getvalue()).decode("ascii")


def dynamics(samples, rate, notes):
    """Measure level in 50 ms windows clipped to each isolated note."""
    levels = []
    peak = 1e-8
    for note in notes:
        start, stop = (round(note[key] * rate) for key in ("t", "end"))
        wave = np.asarray(samples[start:stop], dtype=np.float64)
        energy = np.r_[0, np.cumsum(wave ** 2)]
        times = np.arange(len(note["curve"]))
        left = np.clip((times - 2) * rate // 100, 0, len(wave))
        right = np.clip((times + 3) * rate // 100, 0, len(wave))
        rms = np.sqrt((energy[right] - energy[left]) / np.maximum(1, right - left))
        peak = max(peak, rms.max(initial=0))
        levels.append(rms)
    for note, rms in zip(notes, levels, strict=True):
        values = np.floor(1000 * rms / peak + 0.5).astype(int)
        note["levels"] = values.tolist()
        note["velocity"] = max(1, int(112 * np.sqrt(values[:12].max(initial=0) / 1000) + 0.5))


def articulation(note, curve, hop):
    cents = [100 * (m - note.midi) if m is not None else np.nan for m in curve[2:-1]]
    bend, vibrato = motion(cents, hop)
    guide = getattr(note, "guide", None)
    if guide:
        local = (np.asarray(guide.values[2:-1]) - note.midi) * 100
        vibrato, depth = cycles(local, np.ones(len(local), dtype=bool))
        return dict(bend=bend, vibrato=vibrato, depth=depth, paired=True)
    return dict(bend=bend, vibrato=vibrato)


def analyze(samples, rate, notes):
    independent = isinstance(notes[0], TimedNote)
    lead = isinstance(notes[0], LeadNote)
    if independent:
        if not lead:
            mono = resample(samples, rate)
            curves = string_pitch(mono, notes, melody(mono, notes))
        hop = 0.01
        pitch = []
    else:
        hop = round(0.01 * rate) / rate
        frames = track_pitch(samples, rate, [(n.time, n.midi) for n in notes])
        pitch = [round(float(69 + 12 * np.log2(p.hz / 440)), 3) if p.hz else None for p in frames]
    attacks = []
    for i, n in enumerate(notes):
        if lead:
            attacks.append(dict(t=n.time, end=n.end, midi=n.midi, string=n.string, fret=n.fret,
                                curve=list(n.curve), bend=n.bend, vibrato=n.vibrato, depth=n.depth))
            if n.slide:
                attacks[-1]["slide"] = n.slide
            if n.prebend:
                attacks[-1]["prebend"] = n.prebend
            continue
        start = round(n.time / hop)
        if independent:
            values = curves[start:round(n.end / hop), n.string - 1]
            curve = [round(float(m), 3) if np.isfinite(m) else None for m in values]
        else:
            end = round(notes[i + 1].time / hop) if i + 1 < len(notes) else len(pitch)
            curve = pitch[start:end]
        note = dict(t=n.time, midi=n.midi, string=n.string, fret=n.fret, **articulation(n, curve, hop))
        if independent:
            note.update(end=n.end, curve=curve)
        attacks.append(note)
    # A chord's total energy cannot stand in for the level of each string.
    if lead:
        dynamics(samples, rate, attacks)
    peaks = [round(float(np.max(np.abs(chunk))), 4) for chunk in np.array_split(samples, min(1600, len(samples)))]
    return dict(notes=attacks, pitch=pitch, hop=hop, duration=len(samples) / rate, peaks=peaks, lead=lead)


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


def recording_data(samples, rate, notes, title, reference=None, source=None):
    if not notes:
        raise ValueError("No guitar notes detected")
    data = analyze(samples, rate, notes)
    data.update(title=title, audio=audio_uri(samples, rate),
                midi=base64.b64encode(performance(data)).decode("ascii"))
    if reference is not None:
        reference = list(reference)
        data.update(reference=compare(notes, reference), source=source)
        if isinstance(notes[0], TimedNote):
            data["anchors"] = [[n.time, n.midi, n.string] for n in reference]
    return data


def document(data, model=None, *, bank=None, library=None):
    from .studio import embed

    template = Path(__file__).with_name("player.html").read_text()
    template = embed(template, model, library=library)
    for panel in ("shape", "note", "ear"):
        for token, extension in (("STYLE", "css"), ("DIALOG", "html"), ("EDITOR", "js")):
            content = Path(__file__).with_name(f"{panel}.{extension}").read_text()
            template = template.replace(f"__{panel.upper()}_{token}__", content)
    playback = "\n".join(Path(__file__).with_name(name).read_text()
                         for name in ("levels.js", "retune.js", "playback.js"))
    template = template.replace("__PLAYBACK__", playback)
    score = Path(__file__).with_name("score")
    sheet = "\n".join((score / name).read_text() for name in
                      ("pulse.js", "bars.js", "staff.js", "musicxml.js", "score.js"))
    template = template.replace("__SHEET__", sheet)
    template = template.replace("__SHEET_DIALOG__", (score / "score.html").read_text())
    template = template.replace("__SHEET_STYLE__", (score / "score.css").read_text())
    template = template.replace("__FINGERING_EDITOR__", Path(__file__).with_name("editor.js").read_text())
    template = template.replace("__MIDI_WRITER__", Path(__file__).with_name("midi.js").read_text())
    template = template.replace("__SOUNDBANK__", json.dumps(bank, allow_nan=False).replace("<", "\\u003c"))
    return template.replace("__RECORDING__", json.dumps(data, allow_nan=False).replace("<", "\\u003c"), 1)


def render(samples, rate, notes, title, reference=None, source=None):
    return document(recording_data(samples, rate, notes, title, reference, source))


def guitarset(root, name, part):
    stem = name + "_" + part
    with ZipFile(root / "audio_mono-mic.zip") as audio:
        samples, rate = read_audio(io.BytesIO(audio.read(stem + "_mic.wav")))
    with ZipFile(root / "annotation.zip") as labels:
        reference = annotations(json.loads(labels.read(stem + ".jams")))
    return samples, rate, reference


def guitarset_take(root, name, part, title, model, transcribe, *, calibrated=False, pairs=False):
    samples, rate, reference = guitarset(root, name, part)
    notes = transcribe(samples, rate, model)
    label = "Rhythm" if part == "comp" else "Solo"
    source = f"GuitarSet v1.1.0 · {name} · {label}"
    if calibrated:
        source += " · Calibrated"
    elif getattr(model, "string_profiles", None) is not None:
        source += " · Estimated strings"
    data = recording_data(samples, rate, notes, title, reference, source)
    data.update(part=label, pairs=pairs)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    input_file = parser.add_mutually_exclusive_group(required=True)
    input_file.add_argument("wav", type=Path, nargs="?")
    input_file.add_argument("--guitarset", help="Track stem such as 04_BN3-119-G")
    parser.add_argument("--data", type=Path, default=Path("data"))
    models = parser.add_mutually_exclusive_group()
    models.add_argument("--model", type=Path, help="Phrase model (default runs/phrase.npz)")
    models.add_argument("--neural-model", type=Path, help="Include simultaneous notes and per-string pitch")
    parser.add_argument("--profile", type=Path, help="Use a string profile from fretline.calibrate")
    parser.add_argument("--samples", type=Path, help="Embed an electric guitar from fretline.samples")
    parser.add_argument("--studio", action="store_true", help="Embed the neural model and local file importer")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--lead", action="store_true", help="Follow one guitar voice on the solo or input WAV")
    mode.add_argument("--double-stops", action="store_true", help="Follow bends over a ringing string")
    parser.add_argument("--comp", action="store_true", help="Use the GuitarSet rhythm recording")
    parser.add_argument("--output", type=Path, default=Path("runs/player.html"))
    parser.add_argument("--title")
    args = parser.parse_args()
    if (args.studio or args.lead or args.double_stops) and args.model:
        parser.error("The studio, lead and double stop modes require a neural model")
    if (args.studio or args.lead or args.double_stops) and not args.neural_model:
        args.neural_model = Path("runs/neural.npz")
    if args.comp and args.lead and not args.studio:
        parser.error("--lead only applies to the solo part in a GuitarSet recording")
    if args.comp and not (args.guitarset and args.neural_model):
        parser.error("--comp requires --guitarset and a neural model")
    if args.profile and not args.neural_model:
        parser.error("--profile requires --neural-model or --studio")
    if args.neural_model:
        from functools import partial

        from . import calibrate, lead, network, polyphony

        model = network.load_model(args.neural_model)
        profile = calibrate.Profile.load(args.profile) if args.profile else None
        if args.lead:
            transcribe = partial(lead.transcribe, profile=profile)
        else:
            transcribe = partial(polyphony.transcribe, profile=profile, pairs=args.double_stops)
    else:
        model = load_model(args.model or Path("runs/phrase.npz"))
        transcribe = decode
    title = args.title or args.guitarset or args.wav.stem
    if args.guitarset:
        def take(part):
            read = partial(polyphony.transcribe, profile=profile) if part == "comp" and args.lead else transcribe
            return guitarset_take(args.data, args.guitarset, part, title, model, read,
                                  calibrated=bool(args.profile), pairs=args.double_stops)

        data = take("comp" if args.comp else "solo")
        if args.studio:
            data["partner"] = take("solo" if args.comp else "comp")
    else:
        samples, rate = read_audio(str(args.wav))
        data = recording_data(samples, rate, transcribe(samples, rate, model), title)
        data["pairs"] = args.double_stops
    bank = None
    if args.samples:
        from .samples import load_bank

        bank = load_bank(args.samples)
    html = document(data, model if args.studio else None, bank=bank)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x") as output:
        output.write(html)


if __name__ == "__main__":
    main()
