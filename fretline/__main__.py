"""Transcribe a guitar melody to timed string and fret positions."""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

from .audio import read_audio, transcribe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path)
    parser.add_argument("--model", type=Path, default=Path("runs/strings.npy"))
    args = parser.parse_args()
    notes = transcribe(*read_audio(str(args.wav)), np.load(args.model, allow_pickle=False))
    writer = csv.writer(sys.stdout)
    writer.writerow(["onset_s", "midi", "string", "fret"])
    for note in notes:
        writer.writerow([f"{note.time:.3f}", note.midi, note.string, note.fret])


if __name__ == "__main__":
    main()
