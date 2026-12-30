import io
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from fretline import egipt_benchmark as egipt
from fretline.lead import LeadNote


def played(slide, string=2):
    return LeadNote(0, 62, string, .4, (62,) * 40, 0, 0, 0, slide)


class EGIPTTests(unittest.TestCase):
    def test_prebend_requires_one_pick_and_the_right_interval(self):
        note = LeadNote(.1, 62, 2, .7, (64,) * 20 + (62,) * 40, 0, 0, 0, prebend=196)
        for technique, notes, count in [("bend-down-wholetone", [note], 1), ("bend-down-halftone", [note], 0),
                                        ("bend-down-wholetone", [note, played(0)], 0), ("pull-off", [note], 0)]:
            stats = egipt.counts(technique, 2, notes)
            self.assertEqual(stats["prebend_string"], count)
            self.assertEqual(stats["prebend_predicted"], 1)

    def test_distance_direction_string_and_one_pick(self):
        for notes, expected in [([], (0, 0, 0, 0)), ([played(-2)], (1, 1, 1, 1)),
                                ([played(2, 3)], (1, 1, 1, 0)), ([played(-1)], (1, 0, 0, 0)),
                                ([played(2), played(0)], (1, 1, 0, 0)), ([played(2)] * 2, (1, 0, 0, 0))]:
            stats = egipt.counts("slide-wholetone", 2, notes)
            self.assertEqual(tuple(stats["slide_" + k] for k in ("matches", "distance", "one_pick", "string")),
                             expected)

    def test_microphone_and_pickup_filter_excludes_metadata_and_counts_confusions(self):
        path = "EG-IPT/HB-couple/DI/slide/HB-couple_slide-halftone_61-70_2s_DI.wav"
        other = "EG-IPT/HB-couple/DI/pull-off/HB-couple_pull-off_91-114_3s_DI.wav"
        with ZipFile(io.BytesIO(), "w") as archive:
            for name in [path, "__MACOSX/" + path, path.replace("couple", "neck"), path.replace("DI", "dyn"), other]:
                archive.writestr(name, b"")
            with (patch.object(egipt, "audio", return_value=[]),
                  patch.object(egipt, "transcribe", side_effect=([played(1)], [played(-2)])) as run):
                result = egipt.evaluate(archive, None)
                self.assertEqual(run.call_count, 2)
            self.assertEqual(result["counts"]["slide_string"], 1)
            self.assertEqual(result["counts"]["clips"], 2)
            self.assertEqual(result["classes"]["pull-off"]["slide_predicted"], 1)
            self.assertAlmostEqual(result["slide_f1"], 2 / 3)
            with self.assertRaisesRegex(ValueError, "No matching clips"):
                egipt.evaluate(archive, None, pickup="bridge")
            archive.writestr(path.replace("2s", "7s"), b"")
            with self.assertRaisesRegex(ValueError, "string"):
                list(egipt.recordings(archive, "couple", "DI", ["slide"]))
