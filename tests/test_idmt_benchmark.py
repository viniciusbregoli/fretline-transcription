from importlib.util import find_spec
import io
import unittest
from unittest.mock import patch
import wave
from zipfile import ZipFile

import numpy as np

from fretline import idmt_benchmark as idmt
from fretline.fingering import OPEN
from fretline.lead import LeadNote
from fretline.polyphony import TimedNote
from fretline.spectrum import RATE


def event(pitch, string, fret, time=0, technique="NO"):
    return (f"<event><pitch>{pitch}</pitch><onsetSec>{time}</onsetSec><offsetSec>{time + .4}</offsetSec>"
            f"<stringNumber>{string}</stringNumber><fretNumber>{fret}</fretNumber>"
            f"<expressionStyle>{technique}</expressionStyle></event>")


def xml(*events):
    return "<recording><transcription>" + "".join(events) + "</transcription></recording>"


class IDMTTests(unittest.TestCase):
    def test_annotations_follow_archive_paths_and_reverse_string_numbers(self):
        with ZipFile(io.BytesIO(), "w") as archive:
            archive.writestr("root/dataset1/Guitar/annotation/a.xml", xml(event(40, 1, 0)))
            archive.writestr("root/dataset2/annotation/AR_Lick11_KNVSBHD.xml",
                             xml(event(64, 6, 0, .8), event(60, 4, 5, .3, "BE")))
            archive.writestr("root/dataset4/annotation/tempo.xml", "<beats/>")
            single, lick = idmt.recordings(archive)
        self.assertEqual(single, ("singles", "root/dataset1/Guitar/audio/a.wav", [idmt.Label(0, 40, 6, .4, 0, "NO")]))
        self.assertEqual(lick[:2], ("phrases", "root/dataset2/audio/AR_Lick11_KN.wav"))
        self.assertEqual([(n.time, n.string, n.technique) for n in lick[2]], [(.3, 3, "BE"), (.8, 1, "NO")])
        for bad in (xml(), xml(event(40, 0, 0)), xml(event(40, 7, 0)), xml(event(40, 1, 0, -.1))):
            with self.assertRaises(ValueError):
                idmt.annotations(bad)

    def test_markers_keep_false_positives_and_match_once_with_or_without_string(self):
        truth = idmt.annotations(xml(event(60, 4, 5, .1, "BE"), event(69, 3, 7, .8, "HA")))
        notes = [TimedNote(.05, 60, 2, .5), TimedNote(.15, 60, 2, .6), TimedNote(.8, 69, 4, 1.2)]
        tags = [dict(bend=100, vibrato=0), dict(bend=120, vibrato=0), dict(bend=0, vibrato=0)]
        counts = idmt.counts(truth, notes, tags)
        self.assertEqual(counts["bend_matches"], 1)
        self.assertEqual(counts["bend_predicted"], 2)
        self.assertEqual(counts["bend_tabs"], 0)
        self.assertEqual(counts["different_fret"], 1)
        self.assertEqual(counts["tabs"], 1)
        self.assertEqual(counts["frets"], 0)
        report = idmt.report(counts)
        self.assertAlmostEqual(report["bend_f1"], 2 / 3)
        self.assertIsNone(report["vibrato_f1"])

    def test_short_bends_and_slide_confusion_use_reference_durations_and_pitches(self):
        truth = [idmt.Label(0, 60, 3, .22, 5, "BE"), idmt.Label(.5, 62, 3, .8, 7, "SL")]
        detected = [TimedNote(.01, 60, 3, .3), TimedNote(.51, 62, 3, .71)]
        stats = idmt.counts(truth, detected, [dict(bend=100, vibrato=0)] * 2)
        self.assertEqual(stats["short_bend_reference"], 1)
        self.assertEqual(stats["short_bend_matches"], 1)
        self.assertEqual(stats["slide_as_bend"], 1)
        self.assertEqual(stats["bend_matches"], 1)

    def test_slide_interval_and_sounding_destination_are_independent(self):
        def slide(time):
            distance = "<modulationFrequencyRange>-200</modulationFrequencyRange>"
            return event(62, 4, 7, time, "SL").replace("</event>", distance + "</event>")

        truth = idmt.annotations(xml(slide(0), slide(1), slide(2)))
        self.assertEqual(truth[0].slide_cents, -200)
        notes = [LeadNote(0, 62, 3, .2, (62,) * 20, 0, 0, 0, -2),
                 LeadNote(1, 62, 2, 1.4, (62,) * 20 + (60,) * 20, 0, 0, 0, 2)]
        stats = idmt.counts(truth, notes, [dict(slide=n.slide) for n in notes])
        self.assertEqual(stats["slide_matches"], 2)
        self.assertEqual(stats["slide_tabs"], 1)
        self.assertEqual(stats["slide_distances"], 1)
        self.assertEqual(stats["slide_frames"], 120)
        self.assertEqual(stats["slide_voiced"], 60)
        self.assertEqual(stats["slide_landed"], 1)
        self.assertAlmostEqual(idmt.report(stats)["slide_f1"], .8)

    @unittest.skipUnless(find_spec("scipy"), "Requires SciPy")
    def test_16_and_24_bit_recordings_keep_their_level(self):
        with ZipFile(io.BytesIO(), "w") as archive:
            for width, channels in [(2, 1), (3, 1), (2, 2)]:
                data = io.BytesIO()
                with wave.open(data, "wb") as wav:
                    wav.setparams((channels, width, RATE, 2, "NONE", ""))
                    level = 1 << (8 * width - 2)
                    data_points = [-level, level] if channels == 1 else [-level, 0, 0, level]
                    wav.writeframes(b"".join(x.to_bytes(width, "little", signed=True) for x in data_points))
                name = f"{width}-{channels}.wav"
                archive.writestr(name, data.getvalue())
                np.testing.assert_allclose(idmt.audio(archive, name), [-.5 / channels, .5 / channels])

    def test_calibration_uses_only_open_plucks_in_bass_to_treble_order(self):
        entries = []
        tracks = {}
        for string, pitch in enumerate(OPEN, 1):
            name = f"FS_{string}_fret_0-20.wav"
            labels = idmt.annotations(xml(event(pitch, 7 - string, 0, .1), event(pitch + 1, 7 - string, 1, .6)))
            entries.append(("positions", name, labels))
            x = np.zeros(RATE)
            x[RATE // 10:RATE // 2] = string
            x[RATE // 2:] = 99
            tracks[name] = x
        entries.append(("phrases", "FS_Lick11_FN.wav", []))
        with (patch.object(idmt, "audio", side_effect=lambda _, name: tracks[name]),
              patch.object(idmt, "calibrate", return_value="profile") as calibrate):
            self.assertEqual(idmt.open_strings(None, entries), {"FS": "profile"})
            take, rate = calibrate.call_args.args
            self.assertEqual(rate, RATE)
            np.testing.assert_equal(take.reshape(6, -1).max(axis=1), [6, 5, 4, 3, 2, 1])
            with self.assertRaisesRegex(ValueError, "six"):
                idmt.open_strings(None, entries[1:])
