"""Test six-note calibration on the Guitar Single-Note Recordings dataset."""

import argparse
from collections import defaultdict
import io
import json
from pathlib import Path

import numpy as np

from .calibrate import calibrate
from .curves import follow_bends, melody
from .fingering import OPEN
from .network import load_model, predict
from .polyphony import STEP, THRESHOLD, candidates, decode
from .spectrum import PITCHES, RATE, resample, spectrum


def sources(path):
    import pyarrow.parquet as parquet
    from scipy.io import wavfile

    recordings = defaultdict(dict)
    for batch in parquet.ParquetFile(path).iter_batches(batch_size=8):
        for row in batch.to_pylist():
            positions = recordings[row["source"]]
            string, fret = row["string_number"], row["fret"]
            if (string, fret) in positions or OPEN[string - 1] + fret != row["midi_number"]:
                raise ValueError("Inconsistent string and fret annotations")
            rate, samples = wavfile.read(io.BytesIO(row["audio"]["bytes"]))
            positions[string, fret] = resample(samples, rate)
    return recordings


def strongest(samples, model, profile):
    """Clips may have repeated plucks. Score the strongest attack once per clip."""
    logits = predict(spectrum(samples, RATE), model)
    duration = len(samples) / RATE
    t, p, strength, _, _ = candidates(logits, duration, THRESHOLD)
    confidence = {(f, PITCHES[k]): q for f, k, q in zip(t, p, strength, strict=True)}

    def pick(instrument):
        notes = decode(logits, duration, samples=samples, profile=instrument,
                       examples=getattr(model, "string_profiles", None))
        notes = follow_bends(samples, notes, melody(samples, notes))
        return max(notes, key=lambda n: confidence.get((round(n.time / STEP), n.midi), 0), default=None)

    return pick(None), pick(profile)


def evaluate(positions, model):
    if set(positions) != {(s, f) for s in range(1, 7) for f in range(13)}:
        raise ValueError("Expected frets 0 through 12 on each string")
    setup = np.concatenate([np.r_[np.zeros(RATE // 4), positions[s, 0]] for s in range(6, 0, -1)])
    profile = calibrate(setup, RATE)
    counts = {"clips": 0, "ordinary": {"pitches": 0, "tabs": 0}, "calibrated": {"pitches": 0, "tabs": 0}}
    for (string, fret), samples in positions.items():
        if fret == 0:
            continue
        counts["clips"] += 1
        results = strongest(samples, model, profile)
        for key, note in zip(("ordinary", "calibrated"), results, strict=True):
            if note and note.midi == OPEN[string - 1] + fret:
                counts[key]["pitches"] += 1
                if note.string == string:
                    counts[key]["tabs"] += 1
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/fretboard"))
    parser.add_argument("--model", type=Path, default=Path("runs/neural.npz"))
    parser.add_argument("--split", choices=["train", "validation", "test"], required=True)
    args = parser.parse_args()
    model = load_model(args.model)
    results = {}
    for source, positions in sources(args.data / f"{args.split}-00000-of-00001.parquet").items():
        results[source] = evaluate(positions, model)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
