from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from fretline.calibrate import Profile
from fretline.network import load_model
from fretline.polyphony import decode
from fretline.profiles import attach, instrument
from fretline.timbre import SCALES, combine, string_probabilities
from test_calibration import STRETCH, pluck
from test_neural import activations, example_layers


class ProfileTests(unittest.TestCase):
    def test_measure_two_signal_paths_for_each_string(self):
        from fretline.fingering import OPEN

        def picks(offset):
            for string, pitch in enumerate(OPEN, 1):
                for fret in (offset, offset + 1):
                    yield string, fret, pluck(pitch + fret, STRETCH[string - 1])

        # Neither path alone has the minimum of three estimates per string.
        with patch("fretline.profiles.recording", side_effect=[0, 2]), \
                patch("fretline.profiles.plucks", side_effect=picks):
            profile = instrument(Path(), "P1")
        np.testing.assert_allclose(profile.stretch, STRETCH, rtol=0.05)

    def test_add_guitars_without_changing_weights_or_losing_player_exclusions(self):
        layers = example_layers()
        arrays = {f"{name}{i}": x for i, layer in enumerate(layers)
                  for name, x in zip(("weight", "bias"), layer, strict=True)}
        examples = [Profile(STRETCH, ("01", "00")), Profile(tuple(reversed(STRETCH)))]
        with tempfile.TemporaryDirectory() as folder:
            model = Path(folder) / "example.npz"
            out = model.with_name("out.npz")
            np.savez(model, **arrays)
            with self.assertRaisesRegex(ValueError, "training players"):
                attach(model, out, examples)
            with self.assertRaisesRegex(ValueError, "at least two"):
                attach(model, out, examples[:1])
            self.assertFalse(out.exists())
            np.savez(model, training_players=["02", "01"], **arrays)
            attach(model, out, examples)
            enriched = load_model(out)
            self.assertIsNone(load_model(model).string_profiles)
            with np.load(out) as z:
                self.assertEqual(z["training_players"].tolist(), ["00", "01", "02"])
            with self.assertRaises(FileExistsError):
                attach(model, out, examples)
            with self.assertRaisesRegex(ValueError, "already"):
                attach(out, model, examples)
        np.testing.assert_array_equal(enriched.string_profiles, [p.stretch for p in examples])
        for (w, b), (expected_w, expected_b) in zip(enriched.layers, layers, strict=True):
            np.testing.assert_array_equal(w, expected_w)
            np.testing.assert_array_equal(b, expected_b)

    def test_invalid_profiles_do_not_reach_the_decoder(self):
        layers = example_layers()
        arrays = {f"{name}{i}": x for i, layer in enumerate(layers)
                  for name, x in zip(("weight", "bias"), layer, strict=True)}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "bad.npz"
            for invalid in (np.ones((1, 6)), np.ones((3, 7)), np.zeros((2, 6)), np.full((2, 6), np.nan)):
                np.savez(path, string_profiles=invalid, **arrays)
                with self.assertRaisesRegex(ValueError, "string profiles"):
                    load_model(path)

    def test_a_recording_can_resolve_an_ambiguous_pluck(self):
        votes = np.zeros((10, 2, len(SCALES), 6))
        center = len(SCALES) // 2
        votes[0, 0, center, 0] = .85
        votes[0, 1, center, 1] = .85
        votes[1:, 1, center, 0] = .95
        pitches = np.full(len(votes), 68)
        lone = combine(votes[:1], pitches[:1])
        together = combine(votes, pitches)
        self.assertAlmostEqual(lone[0, 0], lone[0, 1])
        self.assertGreater(together[0, 1], .99)
        np.testing.assert_allclose(together.sum(axis=1), 1)
        # A high E string cannot explain the low E. An impossible match must
        # not tip the instrument choice.
        pitches[1:] = 40
        neutral = combine(votes, pitches)
        np.testing.assert_allclose(neutral[0], lone[0])

    def test_few_or_silent_picks(self):
        bank = np.array([STRETCH, STRETCH[::-1]])
        sample = np.zeros(20000)
        frames = np.array([], dtype=int)
        self.assertEqual(string_probabilities(sample, frames, frames, bank).shape, (0, 6))
        scores = string_probabilities(sample, np.arange(3), np.array([55, 60, 62]), bank)
        np.testing.assert_allclose(scores, 1 / 6)

    def test_manual_calibration_takes_precedence(self):
        profile = Profile(STRETCH)
        bank = np.array([STRETCH, STRETCH[::-1]])
        audio = np.zeros(16000)
        data = activations((1, 32, 64, 2))
        with patch("fretline.polyphony.string_probabilities") as estimate:
            estimate.return_value = np.eye(6)[2:3]
            notes = decode(data, 1, samples=audio, examples=bank)
            estimate.assert_called_once()
            self.assertEqual(notes[0].string, 3)
            estimate.reset_mock()
            manual = decode(data, 1, samples=audio, examples=bank, profile=profile)
            estimate.assert_not_called()
            self.assertEqual(manual, decode(data, 1, samples=audio, profile=profile))
