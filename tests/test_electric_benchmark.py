from types import SimpleNamespace
import unittest
from unittest.mock import call, patch

import numpy as np

from fretline import electric_benchmark
from fretline.lead import LeadNote
from fretline.polyphony import TimedNote
from fretline.spectrum import RATE


def message(delta, kind="note_on", channel=0, midi=64, velocity=90):
    return SimpleNamespace(time=delta, type=kind, channel=channel, note=midi, velocity=velocity)


class ElectricBenchmarkTests(unittest.TestCase):
    def test_bends_use_identical_pickup_matches_before_and_after(self):
        truth = [TimedNote(.1, 62, 3, .3), TimedNote(.4, 62, 2, .6)]

        def bend(t, string):
            return LeadNote(t, 62, string, t + .2, (), 140, 0, 0)

        original = [bend(.11, 2), bend(.38, 2), bend(.9, 3)]
        revised = [bend(.11, 3), bend(.38, 3), bend(.9, 2)]
        self.assertEqual(electric_benchmark.bend_counts(truth, original, revised),
                         dict(markers=3, matches=2, before=1, after=1, lost=1))

    def test_midi_channels_are_independent_and_all_messages_advance_time(self):
        notes = electric_benchmark.annotations([
            message(.125, "control_change"),
            message(0, channel=1),
            message(.125),
            message(.125, velocity=0),
            message(.125, "note_off", channel=1),
        ])
        self.assertEqual(notes, [TimedNote(.125, 64, 2, .5), TimedNote(.25, 64, 1, .375)])

    def test_repeated_pick_closes_previous_and_ignores_short_or_incomplete_events(self):
        notes = electric_benchmark.annotations([
            message(.2), message(.03), message(.04), message(.5),
        ])
        self.assertEqual(len(notes), 2)
        self.assertAlmostEqual(notes[0].time, .23)
        self.assertAlmostEqual(notes[0].end, .27)
        self.assertEqual(notes[1].time, notes[0].end)
        self.assertAlmostEqual(notes[1].end, .77)

    def test_pooled_scores_use_pickup_only_as_a_reference(self):
        high = TimedNote(.1, 64, 1, .5)
        wrong_string = TimedNote(.1, 64, 2, .5)
        late_end = TimedNote(.55, 57, 3, 1.2)
        pieces = {"01": [high], "02": [high, TimedNote(.55, 57, 3, .88)]}
        x, y = np.zeros(8000), np.ones(20000)
        with (patch.object(electric_benchmark, "recording", side_effect=[x, y]) as audio,
              patch.object(electric_benchmark, "transcribe", side_effect=[[wrong_string], [late_end]]) as run):
            result = electric_benchmark.evaluate("root", "net", pieces, "micamp")
        self.assertEqual(audio.call_args_list, [
            call("root", "P3", "micamp", name, group="music") for name in pieces
        ])
        self.assertEqual(run.call_args_list, [call(x, RATE, "net"), call(y, RATE, "net")])
        self.assertEqual(result["note_f1"], .8)
        self.assertEqual(result["tab_f1"], .4)
        self.assertEqual(result["note_with_end_f1"], .4)
        self.assertEqual(result["tab_with_end_f1"], 0)
        self.assertEqual(result["pieces"]["02"]["tabs"], 1)

    def test_high_frets_are_measured_on_the_played_string(self):
        lower = TimedNote(0, 75, 1, .3)
        high = TimedNote(.5, 76, 1, .8)
        other_string = TimedNote(0, 75, 2, .3)
        pieces = {"01": [lower, high, TimedNote(1, 87, 1, 1.2)]}
        with (patch.object(electric_benchmark, "recording"),
              patch.object(electric_benchmark, "transcribe", return_value=[other_string, high])):
            counts = electric_benchmark.evaluate(None, None, pieces, "micamp")["counts"]
        self.assertEqual(counts["reference"], 3)
        self.assertEqual(counts["high_reference"], 1)
        self.assertEqual(counts["high_predictions"], 2)
        self.assertEqual(counts["high_tabs"], 1)
