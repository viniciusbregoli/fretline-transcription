from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from fretline import augmentation, neural_benchmark
from fretline.polyphony import TimedNote
from fretline.spectrum import RATE


class AugmentationTests(unittest.TestCase):
    def test_normalize_the_pick_without_amplifying_silent_slots(self):
        clip = np.full(4096, 0.2, np.float32)
        clip[2000:] *= 0.5
        with patch.object(augmentation, "plucks", return_value=[(6, 8, clip)]):
            audio = augmentation.bank(None)[6, 8]
        self.assertAlmostEqual(float(audio[0]), 1, places=5)
        self.assertAlmostEqual(float(audio[-1]), .5, places=5)
        with patch.object(augmentation, "plucks", return_value=[(2, 3, np.zeros_like(clip))]):
            with self.assertRaisesRegex(ValueError, "string 2, fret 3"):
                augmentation.bank(None)

    def test_transposition_preserves_shape_time_and_playability(self):
        notes = [TimedNote(.1, 41, 6, .4), TimedNote(.1, 48, 5, .25), TimedNote(6, 86, 1, 7)]
        moved = list(augmentation.transpose(notes, np.random.default_rng(42)))
        self.assertEqual([n.string for n in moved], [6, 5, 1])
        self.assertTrue(all(0 <= n.fret <= 22 for n in moved))
        self.assertEqual(moved[1].fret - moved[0].fret, 2)
        self.assertEqual(moved[1].time, moved[0].time)
        self.assertNotEqual(moved[0].time, notes[0].time)
        self.assertAlmostEqual(moved[0].end / notes[0].end, moved[2].time / notes[2].time)

    def test_another_pick_stops_the_old_string_and_a_sample_cannot_outlive_its_audio(self):
        notes = [TimedNote(.1, 64, 1, .5), TimedNote(.1, 60, 2, .4),
                 TimedNote(.2, 65, 1, 1.5), TimedNote(.3, 53, 4, .31)]
        clip = np.ones(RATE // 2, np.float32)
        tones = {(n.string, n.fret): clip for n in notes}
        audio, labels = augmentation.render(notes, tones, np.random.default_rng(3))
        self.assertEqual(labels, [TimedNote(.1, 64, 1, .2), notes[1], TimedNote(.2, 65, 1, .7)])
        np.testing.assert_array_equal(clip, 1)
        self.assertFalse(audio[:RATE // 10].any())
        self.assertTrue(audio[RATE // 4] > 0)
        self.assertFalse(audio[7 * RATE // 10:].any())

    def test_phrases_read_only_the_requested_training_players(self):
        seen = []

        def parse(tag):
            seen.append(tag)
            return [TimedNote(.1, 64, 1, .2)]

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with ZipFile(root / "annotation.zip", "w") as archive:
                for player in ["00", "04"]:
                    for i in range(6):
                        for part in ("solo", "comp"):
                            archive.writestr(f"{player}_{i}_{part}.jams", f'"{player}"')
            bank = {(1, i): np.full(2400, 1., np.float32) for i in range(23)}
            with (patch.object(augmentation, "recording") as audio,
                  patch.object(augmentation, "bank", return_value=bank)):
                phrases = list(augmentation.phrases(root, root, {"00"}, parse))
        self.assertEqual(seen, ["00"] * 4)
        self.assertEqual(len(phrases), 4)
        self.assertEqual([c.args[1:3] for c in audio.call_args_list], list(augmentation.SOURCES))

    def test_electric_examples_use_the_same_release_targets_as_the_recordings(self):
        note = TimedNote(.1, 67, 1, .4)
        audio = np.ones(RATE, np.float32)
        with (patch.object(neural_benchmark, "recordings", return_value=[]),
              patch.object(augmentation, "phrases", return_value=[(audio, [note])]) as added):
            self.assertEqual(list(neural_benchmark.training_data(None, {"00"})), [])
            added.assert_not_called()
            [(features, targets)] = neural_benchmark.training_data(
                None, {"00"}, releases=True, electric=Path("techs")
            )
        self.assertEqual(targets.shape, (len(features), 47, 9))
        self.assertEqual(targets[5, 27, 0], 1)
        self.assertEqual(targets[20, 27, 8], 1)
