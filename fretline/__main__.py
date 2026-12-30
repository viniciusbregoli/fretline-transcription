"""Transcribe a guitar recording to timed string and fret positions."""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

from .audio import read_audio, transcribe
from .phrase import decode, load_model
from .pitch import track_pitch


def write_pitch(writer, samples, rate, notes):
    writer.writerow(["time_s", "hz", "periodicity", "onset_s", "midi", "string", "fret", "cents_from_midi"])
    events = [(n.time, n.midi) for n in notes]
    for frame in track_pitch(samples, rate, events):
        hz = "" if frame.hz is None else f"{frame.hz:.3f}"
        row = [f"{frame.time:.6f}", hz, f"{frame.periodicity:.4f}"]
        if frame.event_index is None:
            writer.writerow(row + [""] * 5)
            continue
        note = notes[frame.event_index]
        cents = ""
        if frame.hz is not None:
            offset = 1200 * np.log2(frame.hz / 440) + 100 * (69 - note.midi)
            cents = f"{offset:.2f}"
        writer.writerow(row + [f"{note.time:.3f}", note.midi, note.string, note.fret, cents])


def write_string_pitch(writer, notes, curves):
    writer.writerow(["time_s", "hz", "onset_s", "end_s", "midi", "string", "fret", "cents_from_midi"])
    active = {}
    i = 0
    for frame, pitches in enumerate(curves):
        while i < len(notes) and round(notes[i].time * 100) <= frame:
            active[notes[i].string] = notes[i]
            i += 1
        for string, note in sorted(active.items()):
            if round(note.end * 100) <= frame:
                del active[string]
                continue
            pitch = pitches[string - 1]
            hz = cents = ""
            if np.isfinite(pitch):
                hz = f"{440 * 2 ** ((pitch - 69) / 12):.3f}"
                cents = f"{100 * (pitch - note.midi):.2f}"
            writer.writerow([f"{frame / 100:.3f}", hz, f"{note.time:.3f}", f"{note.end:.3f}",
                             note.midi, string, note.fret, cents])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path)
    models = parser.add_mutually_exclusive_group()
    models.add_argument("--model", type=Path, help="String model (default runs/strings.npy)")
    models.add_argument("--phrase-model", type=Path, help="Rescore attacks and strings using a trained forest")
    models.add_argument("--neural-model", type=Path, help="Transcribe simultaneous notes and their releases")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--lead", action="store_true", help="Follow a single guitar voice with the neural model")
    mode.add_argument("--double-stops", action="store_true", help="Follow bends over a ringing string")
    parser.add_argument("--profile", type=Path, help="Use a string profile from fretline.calibrate")
    parser.add_argument("--suppress-retriggers", action="store_true",
                        help="Filter possible extra attacks during bends and vibrato")
    parser.add_argument("--pitch", action="store_true", help="Write a pitch curve instead of one row per attack")
    args = parser.parse_args()
    if args.lead or args.double_stops:
        if args.phrase_model or args.model:
            parser.error("--lead and --double-stops require a neural model")
        args.neural_model = args.neural_model or Path("runs/neural.npz")
    if args.phrase_model and args.suppress_retriggers:
        parser.error("The phrase model needs unfiltered attacks")
    if args.neural_model and args.suppress_retriggers:
        parser.error("The neural model detects its own attacks")
    if args.profile and not args.neural_model:
        parser.error("--profile requires --neural-model")
    writer = csv.writer(sys.stdout)
    samples, rate = read_audio(str(args.wav))
    if args.neural_model:
        from . import calibrate, curves, network, polyphony

        profile = calibrate.Profile.load(args.profile) if args.profile else None
        model = network.load_model(args.neural_model)
        notes, mono, pitch = polyphony.analyze(samples, rate, model, profile=profile, pairs=args.double_stops)
        if args.lead:
            from . import lead

            notes = lead.track(mono, notes, pitch, profile=profile, examples=model.string_profiles)
        if args.pitch:
            measured = lead.contours(notes) if args.lead else curves.string_pitch(mono, notes, pitch)
            write_string_pitch(writer, notes, measured)
            return
    elif args.phrase_model:
        notes = decode(samples, rate, load_model(args.phrase_model))
    else:
        notes = transcribe(samples, rate, np.load(args.model or "runs/strings.npy", allow_pickle=False),
                           suppress_retriggers=args.suppress_retriggers)
    if args.pitch:
        write_pitch(writer, samples, rate, notes)
        return
    writer.writerow(["onset_s", "midi", "string", "fret"] + (["end_s"] if args.neural_model else []))
    for note in notes:
        row = [f"{note.time:.3f}", note.midi, note.string, note.fret]
        if args.neural_model:
            row.append(f"{note.end:.3f}")
        writer.writerow(row)


if __name__ == "__main__":
    main()
