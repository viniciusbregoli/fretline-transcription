"""Measure tablature and technique markers on a local IDMT-SMT-GUITAR V2 archive."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import io
import json
from pathlib import Path, PurePosixPath
import warnings
from xml.etree.ElementTree import fromstring
from zipfile import ZipFile

import numpy as np

from . import lead
from .benchmark import matching_pairs
from .calibrate import calibrate
from .curves import string_pitch
from .network import load_model
from .neural_benchmark import score
from .player import articulation
from .polyphony import TimedNote, analyze
from .spectrum import RATE, resample


@dataclass(frozen=True)
class Label(TimedNote):
    printed_fret: int
    technique: str
    slide_cents: float | None = None


def annotations(data):
    result = []
    for e in fromstring(data).findall("./transcription/event"):
        # IDMT numbers the bass string 1. A harmonic's sounding pitch
        # need not equal the open string plus the touched fret.
        string = 7 - int(e.findtext("stringNumber"))
        technique = e.findtext("expressionStyle")
        distance = e.findtext("modulationFrequencyRange") if technique == "SL" else None
        note = Label(float(e.findtext("onsetSec")), int(e.findtext("pitch")), string,
                     float(e.findtext("offsetSec")), int(e.findtext("fretNumber")),
                     technique, float(distance) if distance else None)
        if not 1 <= string <= 6 or not 0 <= note.time < note.end:
            raise ValueError("Invalid string or note times")
        result.append(note)
    if not result:
        raise ValueError("No note annotations")
    return sorted(result, key=lambda n: n.time)


def recordings(archive):
    for path in map(PurePosixPath, archive.namelist()):
        if path.suffix != ".xml" or path.parent.name != "annotation":
            continue
        subset = path.parts[1]
        if subset not in ("dataset1", "dataset2", "dataset3"):
            continue
        truth = annotations(archive.read(str(path)))
        if subset == "dataset1":
            group = "singles" if len(truth) == 1 else "chords"
        elif subset == "dataset2":
            group = "phrases" if "_Lick" in path.stem else "positions" if "_fret_" in path.stem else "exercises"
        else:
            group = "pieces"
        # The fret runs have stale audioFileName fields. Nine Lick11
        # annotations also append a list of techniques only to the XML.
        stem = path.stem.removesuffix("VSBHD")
        audio = path.parent.parent / "audio" / (stem + ".wav")
        yield group, str(audio), truth


def audio(archive, name):
    from scipy.io import wavfile

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", r"Chunk \(non-data\) not understood", wavfile.WavFileWarning)
        rate, signal = wavfile.read(io.BytesIO(archive.read(name)))
    if signal.dtype.kind != "i":
        raise ValueError(f"Expected signed integer PCM in {name}")
    signal = signal.astype(np.float32) / float(-np.iinfo(signal.dtype).min)
    if signal.ndim == 2:
        signal = signal.mean(axis=1)
    return resample(signal, rate)


def instrument(name):
    return PurePosixPath(name).stem.split("_")[0]


def open_strings(archive, entries):
    plucks = defaultdict(dict)
    for group, name, notes in entries:
        if group != "positions":
            continue
        note = notes[0]
        if note.printed_fret != 0 or note.fret != 0:
            raise ValueError(f"Missing open string in {name}")
        x = audio(archive, name)
        plucks[instrument(name)][note.string] = x[round(note.time * RATE):round(note.end * RATE)]
    result = {}
    gap = np.zeros(RATE // 5, dtype=np.float32)
    for guitar, clips in plucks.items():
        if len(clips) != 6:
            raise ValueError(f"Expected six open plucks for {guitar}")
        take = np.concatenate([np.r_[clips[s], gap] for s in range(6, 0, -1)])
        result[guitar] = calibrate(take, RATE)
    return result


def slide_counts(targets, notes, matches):
    # Count missed attacks as missing frames. Check the sounding destination
    # separately, since the right fret number can hide a truncated curve.
    totals = Counter(slide_distances=sum(ref.slide_cents == 100 * n.slide for ref, n in matches))
    for ref in targets:
        totals["slide_frames"] += round((ref.end - ref.time) * 100)
    for ref, n in matching_pairs(targets, notes):
        if not hasattr(n, "curve"):
            continue
        length = round((ref.end - ref.time) * 100)
        frames = np.arange(len(n.curve)) + round(n.time * 100) - round(ref.time * 100)
        cents = 100 * (np.asarray(n.curve, dtype=float) - ref.midi)
        valid = np.isfinite(cents)
        totals["slide_voiced"] += int((valid & (frames >= 0) & (frames < length)).sum())
        landed = cents[valid & (frames > .62 * length) & (frames < length - 2)]
        if ref.slide_cents is not None and len(landed) >= 3 and abs(np.median(landed) - ref.slide_cents) <= 40:
            totals["slide_landed"] += 1
    return totals


def counts(truth, notes, markers):
    totals = score(truth, notes)
    totals["different_fret"] = sum(n.printed_fret != n.fret for n in truth)
    totals["frets"] = sum(a.printed_fret == b.fret for a, b in matching_pairs(truth, notes, tab=True))
    for key, code in (("bend", "BE"), ("vibrato", "VI"), ("slide", "SL")):
        targets = [n for n in truth if n.technique == code]
        marked = [n for n, tags in zip(notes, markers, strict=True) if tags.get(key)]
        totals[key + "_reference"] = len(targets)
        totals[key + "_predicted"] = len(marked)
        totals[key + "_pitch"] = sum(1 for _ in matching_pairs(targets, notes))
        matches = list(matching_pairs(targets, marked))
        totals[key + "_matches"] = len(matches)
        if key == "bend":
            totals["short_bend_reference"] = sum(n.end - n.time < .24 for n in targets)
            totals["short_bend_matches"] = sum(n.end - n.time < .24 for n, _ in matches)
            slides = [n for n in truth if n.technique == "SL"]
            totals["slide_as_bend"] = sum(1 for _ in matching_pairs(slides, marked))
        if key == "slide":
            totals.update(slide_counts(targets, notes, matches))
        totals[key + "_tabs"] = sum(1 for _ in matching_pairs(targets, marked, tab=True))
    return totals


def report(totals):
    denom = totals["reference"] + totals["predicted"]
    metrics = {name + "_f1": 2 * totals[key] / denom for name, key in
               (("note", "pitches"), ("tab", "tabs"), ("tab_with_end", "tabs_with_end"))}
    for key in ("bend", "vibrato", "slide"):
        n = totals[key + "_reference"] + totals[key + "_predicted"]
        metrics[key + "_f1"] = 2 * totals[key + "_matches"] / n if n else None
    return dict(counts=dict(totals), **metrics)


def evaluate(archive, model, *, calibrated=False):
    entries = list(recordings(archive))
    profiles = open_strings(archive, entries) if calibrated else {}
    results = defaultdict(Counter)
    for group, name, truth in entries:
        if calibrated and group not in ("phrases", "exercises"):
            continue
        profile = profiles[instrument(name)] if calibrated else None
        notes, samples, voice = analyze(audio(archive, name), RATE, model, profile=profile)
        curves = string_pitch(samples, notes, voice)
        markers = [articulation(n, curves[round(n.time * 100):round(n.end * 100), n.string - 1], .01)
                   for n in notes]
        groups = [group]
        if group == "phrases":
            groups.append("phrases_" + instrument(name))
            moving = any(n.technique in ("BE", "VI", "SL") for n in truth)
            groups.append("phrases_moving" if moving else "phrases_other")
        standard = counts(truth, notes, markers)
        for key in groups:
            results[key].update(standard)
        if group in ("phrases", "exercises"):
            solo = lead.track(samples, notes, voice, profile=profile, examples=model.string_profiles)
            tags = [dict(bend=n.bend, vibrato=n.vibrato, slide=n.slide) for n in solo]
            tracked = counts(truth, solo, tags)
            for key in groups:
                results[key + "_lead"].update(tracked)
    return {key: report(totals) for key, totals in sorted(results.items())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("data/IDMT-SMT-GUITAR_V2.zip"))
    parser.add_argument("--model", type=Path, default=Path("runs/ensemble-electric.npz"))
    parser.add_argument("--calibrated", action="store_true",
                        help="Use separate open strings and evaluate only phrases and exercises")
    args = parser.parse_args()
    with ZipFile(args.archive) as archive:
        results = evaluate(archive, load_model(args.model), calibrated=args.calibrated)
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
