from dataclasses import asdict
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from fretline.calibrate import Profile, calibrate, estimate
from fretline.fingering import OPEN
from fretline.inharmonicity import measure, string_scores
from fretline.neural_benchmark import evaluate
from fretline.polyphony import decode
from fretline.spectrum import RATE
from test_neural import activations


STRETCH = (0.023, 0.12, 0.061, 0.22, 0.8, 1.7)


def pluck(midi, slope, rate=RATE, cents=0, *, even_only=False):
    """A stiff string has increasingly sharp upper partials."""
    t = np.arange(int(0.62 * rate)) / rate
    hz = 440 * 2 ** ((midi + cents / 100 - 69) / 12)
    stiffness = np.log(2) / 600 * slope * 2 ** ((midi - 64) / 6)
    result = np.zeros_like(t)
    for k in range(1, 19):
        if even_only and k % 2:
            continue
        frequency = hz * k * np.sqrt(1 + stiffness * (k ** 2 - 1))
        if frequency < 0.48 * rate:
            result += np.sin(2 * np.pi * frequency * t) * np.exp(-t * (0.8 + 0.2 * k)) / k ** 1.1
    return result * 0.25


def six_strings(rate=RATE):
    return np.concatenate([np.r_[np.zeros(rate // 10), pluck(p, s, rate, 5)]
                           for p, s in zip(OPEN[::-1], STRETCH[::-1], strict=True)])


class CalibrationTests(unittest.TestCase):
    def test_open_strings_recover_profile_from_audio_at_both_rates(self):
        for rate in (RATE, 44100):
            profile = calibrate(six_strings(rate), rate)
            np.testing.assert_allclose(profile.stretch, STRETCH, rtol=0.025)
            self.assertEqual(profile.training_players, ())

    def test_same_pitch_on_five_strings_with_tuning_offset(self):
        for i in range(5):
            audio = pluck(64, STRETCH[i], cents=12)
            scores = string_scores(audio, np.array([0]), np.array([64]), STRETCH)
            self.assertEqual(int(scores.argmax()), i)
            self.assertAlmostEqual(float(scores.sum()), 1)

    def test_calibration_falls_back_to_even_partials_when_the_fundamental_is_missing(self):
        samples = np.concatenate([pluck(m, s, even_only=m == 50) for m, s in zip(OPEN, STRETCH, strict=True)])
        np.testing.assert_allclose(calibrate(samples, RATE).stretch, STRETCH, rtol=0.025)

    def test_measurements_across_batches_and_at_the_end_of_audio(self):
        audio = pluck(60, STRETCH[2])
        frames = np.array([0] * 65 + [30])
        pitches = np.full(len(frames), 60)
        values = measure(audio, frames, pitches)
        self.assertTrue(np.isfinite(values).all())
        np.testing.assert_allclose(values[:65, 0], STRETCH[2], rtol=0.025)
        scores = string_scores(np.zeros_like(audio), frames, pitches, STRETCH)
        np.testing.assert_allclose(scores, 1 / 6)

    def test_empty_and_insufficient_audio_cannot_create_a_profile(self):
        for samples in (np.empty(0), np.zeros(RATE), pluck(64, STRETCH[0])):
            with self.assertRaisesRegex(ValueError, "string"):
                calibrate(samples, RATE)
        with self.assertRaises(ValueError):
            Profile((0.1, 0.2))
        with self.assertRaises(ValueError):
            Profile((float("nan"), *STRETCH[1:]))

    def test_profile_overrules_a_wrong_string_without_changing_pitch_or_time(self):
        logits = activations((0, 25, 64, 2))
        self.assertEqual(decode(logits, 0.62)[0].string, 2)
        note, = decode(logits, 0.62, samples=pluck(64, STRETCH[2]), profile=Profile(STRETCH))
        self.assertEqual((note.time, note.end, note.midi, note.string, note.fret), (0, 0.5, 64, 3, 9))
        with self.assertRaisesRegex(ValueError, "waveform"):
            decode(logits, 0.62, profile=Profile(STRETCH))

    def test_profile_preserves_split_and_ignores_unreliable_measurements(self):
        measurements = np.column_stack([np.repeat(STRETCH, 4), np.ones(24)])
        measurements[::4] = [7, 0.05]
        profile = estimate(np.repeat(np.arange(1, 7), 4), measurements, {"02", "01"})
        self.assertEqual(profile, Profile(STRETCH, ("01", "02")))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "profile.json"
            path.write_text(json.dumps(asdict(profile)))
            restored = Profile.load(path)
            self.assertEqual(restored, profile)
            with self.assertRaisesRegex(ValueError, "without the evaluation player"):
                evaluate(Path(folder), "02", [], "solo", profile=restored)
