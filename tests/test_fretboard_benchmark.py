import unittest
from unittest.mock import patch

import numpy as np

from fretline import fretboard_benchmark
from fretline.calibrate import Profile
from fretline.fingering import OPEN
from fretline.polyphony import TimedNote
from fretline.spectrum import RATE
from test_calibration import STRETCH
from test_neural import activations


class FretboardBenchmarkTests(unittest.TestCase):
    def test_score_one_position_per_clip_and_count_abstentions(self):
        positions = {(s, f): np.array([s, f]) for s in range(1, 7) for f in range(13)}
        profile = Profile(STRETCH)

        def predict(clip, model, instrument):
            s, f = clip
            self.assertGreater(f, 0)
            self.assertIs(instrument, profile)
            correct = TimedNote(0.1, int(OPEN[s - 1] + f), int(s), 0.3)
            return (None if f == 1 else correct), correct

        with patch.object(fretboard_benchmark, "calibrate", return_value=profile) as setup, \
                patch.object(fretboard_benchmark, "strongest", side_effect=predict):
            result = fretboard_benchmark.evaluate(positions, None)
        self.assertEqual(result["clips"], 72)
        self.assertEqual(result["ordinary"], {"pitches": 66, "tabs": 66})
        self.assertEqual(result["calibrated"], {"pitches": 72, "tabs": 72})
        opens = setup.call_args.args[0].reshape(6, -1)
        np.testing.assert_array_equal(opens[:, -2:], [[s, 0] for s in range(6, 0, -1)])

    def test_strongest_attack_wins_and_silence_has_no_credit(self):
        x = np.zeros(RATE)
        logits = activations((5, 19, 45, 5), (27, 44, 57, 4))
        logits[5, 5, 0] = 4
        with patch.object(fretboard_benchmark, "predict", side_effect=[logits, activations()]):
            notes = fretboard_benchmark.strongest(x, None, Profile(STRETCH))
            self.assertEqual([n.midi for n in notes], [57, 57])
            self.assertEqual(fretboard_benchmark.strongest(x, None, Profile(STRETCH)), (None, None))

    def test_incomplete_collection_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "frets"):
            fretboard_benchmark.evaluate({}, None)
