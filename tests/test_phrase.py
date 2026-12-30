from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from fretline.fingering import Note
from fretline.phrase import Forest, decode, load_model
from fretline.phrase_benchmark import train
from test_fretline import RATE, tone


def stump(probabilities):
    return Forest(np.array([0]), np.array([-2]), np.array([-2]), np.array([-1]), np.array([-1]),
                  np.array([probabilities]))


class PhraseTests(unittest.TestCase):
    def test_tree_batch(self):
        model = Forest(np.array([0, 3]), np.array([0, -2, -2, -2]), np.array([0.5, -2, -2, -2]),
                       np.array([1, -1, -1, -1]), np.array([2, -1, -1, -1]),
                       np.array([[0.5, 0.5], [1, 0], [0, 1], [1, 0]]))
        np.testing.assert_allclose(model.predict([[0.5], [0.6]]), [[1, 0], [0.5, 0.5]])

    def test_silence_and_rejected_attack(self):
        model = stump([1, 0]), stump([0, 0, 0, 1, 0, 0])
        self.assertEqual(decode(np.zeros(RATE), RATE, model), [])
        self.assertEqual(decode(tone(), RATE, model), [])

    def test_curve_can_correct_the_attack_pitch(self):
        class Sustain:
            def predict(self, rows):
                return np.array([[row[11], 1 - row[11]] for row in rows])

        with patch("fretline.phrase.detect", return_value=[(0.1, 58)]):
            result = decode(tone(), RATE, (Sustain(), stump([0, 0, 0, 1, 0, 0])))
        self.assertEqual(result, [Note(0.1, 57, 4)])

    def test_training_split_and_model_round_trip(self):
        model = stump([0, 1]), stump([0, 0, 0, 1, 0, 0])
        example = ("solo", tone(), RATE, [Note(0.1, 57, 4)])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "phrase.npz"
            with patch("fretline.phrase_benchmark.recordings", return_value=[example]) as recordings:
                with patch("fretline.phrase_benchmark.fit", side_effect=model):
                    train(Path(directory), path)
            recordings.assert_called_once_with(Path(directory), {"00", "01", "02", "03"})
            self.assertEqual(decode(tone(), RATE, load_model(path)), decode(tone(), RATE, model))
