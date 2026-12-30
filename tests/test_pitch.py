import csv
import io
import json
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

import numpy as np

from fretline.__main__ import write_pitch
from fretline.fingering import Note
from fretline.pitch import track_pitch
from fretline.pitch_benchmark import evaluate, reference
from test_fretline import RATE, tone, wav_bytes


def contour(times, hz):
    return {"time": times, "value": [{"frequency": f, "voiced": f > 0} for f in hz]}


class PitchTests(unittest.TestCase):
    def test_bend_into_vibrato(self):
        for rate in [16000, 44100]:
            t = np.arange(rate) / rate
            bend = 2 * np.clip((t - 0.16) / 0.24, 0, 1)
            vibrato = 0.35 * np.sin(2 * np.pi * 6 * (t - 0.4)) * (t >= 0.4)
            for midi in [40, 69, 86]:
                hz = 440 * 2 ** ((midi - 69 + bend + vibrato) / 12)
                phase = 2 * np.pi * np.cumsum(hz) / rate
                samples = 0.4 * np.exp(-2 * t) * sum(np.sin(n * phase) / n for n in range(1, 7))
                frames = list(track_pitch(samples, rate, [(0, midi)]))
                self.assertEqual(len(frames), 100)
                for frame in frames[2:-2]:
                    error = 1200 * np.log2(frame.hz / hz[round(frame.time * rate)])
                    self.assertLess(abs(error), 15)

    def test_unvoiced_and_empty_audio(self):
        self.assertEqual(list(track_pitch(np.array([]), RATE)), [])
        for samples in [np.zeros(RATE), np.random.default_rng(2).normal(size=RATE)]:
            self.assertTrue(all(p.hz is None for p in track_pitch(samples, RATE)))

    def test_event_boundaries_across_batches(self):
        frames = list(track_pitch(np.tile(tone(), 3), RATE, [(0.1, 57), (2.56, 57)]))
        self.assertIsNone(frames[9].event_index)
        self.assertEqual(frames[10].event_index, 0)
        self.assertEqual(frames[255].event_index, 0)
        self.assertEqual(frames[256].event_index, 1)
        self.assertAlmostEqual(frames[256].time, 2.56)

    def test_csv_preserves_note_and_measures_offset(self):
        output = io.StringIO()
        write_pitch(csv.writer(output), tone(), RATE, [Note(0.1, 55, 4)])
        rows = list(csv.DictReader(io.StringIO(output.getvalue())))
        self.assertEqual(rows[0]["midi"], "")
        self.assertEqual(rows[20]["fret"], "5")
        self.assertAlmostEqual(float(rows[20]["cents_from_midi"]), 200, delta=1)
        self.assertEqual(rows[-1]["hz"], "")
        self.assertEqual(rows[-1]["cents_from_midi"], "")


class PitchBenchmarkTests(unittest.TestCase):
    def test_annotation_gaps_and_overlaps(self):
        labels = [contour([0.021, 0.002, 0.03], [220, 440, 0]), contour([0.02], [110])]
        active, hz = reference(labels, np.array([0, 0.01, 0.02, 0.03]))
        self.assertEqual(active.tolist(), [1, 0, 2, 0])
        self.assertEqual(hz[0], 440)

    def test_missing_estimates_count_as_misses(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data = {"annotations": [{"namespace": "pitch_contour",
                                     "data": contour([0.2, 0.8], [220, 220])}]}
            with ZipFile(root / "annotation.zip", "w") as labels, ZipFile(root / "audio_mono-mic.zip", "w") as audio:
                labels.writestr("04_solo.jams", json.dumps(data))
                audio.writestr("04_solo_mic.wav", wav_bytes(tone()))
            result = evaluate(root, "04")
            self.assertEqual(result["coverage"], 0.5)
            self.assertEqual(result["within_10_cents"], 0.5)
            self.assertEqual(result["held_midi_within_50_cents"], 1.0)
