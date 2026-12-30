import unittest
from unittest.mock import patch

import numpy as np

from fretline import string_study as study
from fretline.lead import LeadNote
from fretline.spectrum import RATE


class StringStudyTests(unittest.TestCase):
    def test_grid_covers_four_level_matched_and_faded_takes(self):
        values = np.linspace(.2, .9, RATE)
        with patch.object(study, "audio", return_value=values) as read:
            signal = study.phrase(None)
            self.assertEqual([call.args[1].split("_")[-3] for call in read.call_args_list],
                             ["120-08", "65-20", "123-08", "65-62"])
        for i in range(4):
            first = round((.12 + 1.25 * i) * RATE)
            self.assertGreater(signal[first], .1)
            self.assertEqual(signal[first - 1], 0)
            self.assertEqual(signal[first + RATE - 1], 0)
            self.assertLessEqual(signal[first:first + RATE].max(), .78)
        self.assertEqual(values[-1], .9)
        for signal in (np.zeros(RATE), np.ones(2 * RATE)):
            with patch.object(study, "audio", return_value=signal), self.assertRaises(ValueError):
                study.phrase(None)

    def test_ear_exercise_reuses_the_b_string_and_pairs_equal_intervals(self):
        with (patch.object(study, "audio", return_value=np.ones(RATE)) as read,
              patch.object(study, "melody", return_value=[69, 69, 69.4, np.nan, 84, 70])):
            pairs = study.ear_pairs(None, np.ones(6 * RATE))
        self.assertEqual(read.call_count, 4)
        self.assertEqual([(p["string"], p["start"], p["end"]) for p in pairs],
                         [(2, 69, 71), (2, 71, 69), (1, 69, 70), (1, 70, 69)])
        for pair in pairs:
            for voice in pair["voices"]:
                self.assertEqual("audio" in voice, pair["string"] == 1)
                self.assertEqual(voice["curve"], [None, None, 69.4, None, None, 70])
        self.assertEqual(pairs[1]["voices"][0]["offset"], round(2.62 * RATE))


    def test_only_the_second_tab_receives_the_open_string_profile(self):
        def positions(s):
            return [LeadNote(start, midi, s, start + .4, (midi,) * 40, 0, 0, 0)
                    for start, midi in zip((.12, 1.37, 2.62, 3.87), (69, 69, 69, 71))]

        with (patch.object(study, "audio", return_value=np.ones(RATE)),
              patch.object(study, "open_strings", return_value=("opens", set())),
              patch.object(study, "calibrate", return_value="guitar") as fit,
              patch.object(study.lead, "transcribe", side_effect=[positions(3), positions(2)]) as run):
            auto = study.study(None, "model")
        fit.assert_called_once_with("opens", RATE)
        one, two = run.call_args_list
        self.assertIs(one.args[0], two.args[0])
        self.assertEqual((one.kwargs["profile"], two.kwargs["profile"]), (None, "guitar"))
        cal = auto["partner"]
        self.assertNotIn("audio", cal)
        self.assertNotIn("peaks", cal)
        self.assertEqual(auto["grid"], dict(bpm=96, beats=4, anchor=.12))
        self.assertEqual(auto["reference"], cal["reference"])
        self.assertEqual(auto["anchors"][2], [2.62, 69, 2])
        self.assertEqual([n["fret"] for n in auto["reference"]], [10, 10, 10, 12])
        self.assertEqual([n["fret"] for n in auto["notes"]], [14, 14, 14, 16])
        self.assertIn("EG-IPT", cal["credit"])
