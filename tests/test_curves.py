import csv
import io
import unittest

import numpy as np

from fretline.__main__ import write_string_pitch
from fretline.chord_benchmark import evaluate, examples
from fretline.curves import follow_bends, melody, steady_frames, string_pitch, usual_tuning
from fretline.neural_benchmark import pitch_score
from fretline.polyphony import TimedNote
from test_fretline import RATE, pluck


def octave_vibrato():
    time = np.arange(RATE) / RATE
    low = pluck(np.full(RATE, -12 + .13))
    high = pluck(.26 * np.sin(2 * np.pi * 8 * time))
    return .5 * low + .425 * high


class CurveTests(unittest.TestCase):
    def test_chord_score_counts_each_ringing_string_and_excludes_missing_labels(self):
        name, audio, picks, pitch = next(examples(4, 34))
        self.assertEqual(len({p.string for p in picks}), 4)
        pitch[0][15] = np.nan
        counts = evaluate([(name, audio, picks, pitch)])
        self.assertEqual(counts[name]["frames"], 289)
        self.assertEqual(counts["held"]["frames"], 870)
        self.assertGreater(counts["held"]["within_10"], 700)

    def test_fast_vibrato_does_not_move_the_lower_octave(self):
        notes = [TimedNote(.1, 57, 4, 1.1), TimedNote(.1, 69, 1, 1.1)]
        samples = octave_vibrato()
        measured = string_pitch(samples, notes, melody(samples, notes))
        upper = 69 + .26 * np.sin(2 * np.pi * 8 * np.arange(5, 95) / 100)
        np.testing.assert_allclose(measured[15:105, 3], 57.13, atol=.1)
        np.testing.assert_allclose(measured[15:105, 0], upper, atol=.1)
        self.assertTrue(np.isnan(measured[:, [1, 2, 4, 5]]).all())

    def test_tuning_evidence_stays_on_the_measured_string_and_fret(self):
        target = np.zeros((140, 6))
        target[:60, 1], target[60:120, 1], target[120:, 1] = 63, 64, 65
        target[:, 2] = 63
        initial = np.full_like(target, np.nan)
        initial[:60, 1], initial[60:120, 1], initial[120:, 1] = .08, -.12, .88
        initial[:55, 2] = .2
        tuning = usual_tuning(target, initial, target > 0)
        self.assertAlmostEqual(tuning[0, 1], .08)
        self.assertAlmostEqual(tuning[74, 1], -.12)
        self.assertAlmostEqual(tuning[139, 1], -.02)
        self.assertTrue(np.isnan(tuning[:, 2]).all())

    def test_smoothing_stops_at_picks_and_missing_frames(self):
        values = np.zeros((24, 1))
        values[10:19] = .2
        values[9] = .12
        values[13] = np.nan
        values[14] = .31
        values[19:] = -.2
        times = np.array([9, 13, 14, 19, 20])
        measured = steady_frames(values, values, times, np.zeros_like(times),
                                 np.array([0, 10, 10, 19, 20]), np.array([9, 18, 18, 19, 23]))
        np.testing.assert_allclose(measured, [0, np.nan, .31, -.2, -.2])

    def test_silent_chord_has_no_supported_pitch(self):
        samples = np.zeros(3 * RATE)
        notes = [TimedNote(0, 53, 5, 3), TimedNote(.12, 65, 2, 2.83)]
        measured = string_pitch(samples, notes, np.full(300, np.nan))
        self.assertTrue(np.isnan(measured).all())

    def test_fast_bend_uses_pitch_at_the_pick(self):
        time = np.arange(RATE) / RATE
        samples = pluck(2 * np.clip((time - 0.03) / 0.15, 0, 1) + 0.25 * np.sin(2 * np.pi * 6 * time))
        notes = [TimedNote(0.1, 70, 2, 0.16), TimedNote(0.2, 71, 2, 1.1)]
        recovered = follow_bends(samples, notes, melody(samples, notes))
        self.assertEqual([n.midi for n in recovered], [69])
        self.assertGreater(recovered[0].end, 1.05)

    def test_bend_crosses_two_frets_with_vibrato(self):
        time = np.arange(RATE) / RATE
        curve = 2 * np.clip((time - 0.12) / 0.3, 0, 1) + 0.2 * np.sin(2 * np.pi * 6 * time)
        samples = pluck(curve)
        notes = [TimedNote(0.1, 69, 2, 0.26), TimedNote(0.26, 70, 2, 0.44)]
        pitch = melody(samples, notes)
        recovered = follow_bends(samples, notes, pitch)
        self.assertEqual(len(recovered), 1)
        self.assertEqual(recovered[0].midi, 69)
        self.assertGreater(recovered[0].end, 1.05)
        measured = string_pitch(samples, recovered, pitch)
        self.assertAlmostEqual(np.nanmedian(measured[60:90, 1]), 71, delta=0.1)
        self.assertFalse(np.isfinite(measured[:, 0]).any())

    def test_bend_stops_at_repeated_pick(self):
        time = np.arange(RATE) / RATE
        samples = pluck(2 * np.clip((time - 0.05) / 0.3, 0, 1))
        notes = [TimedNote(0.1, 69, 1, 0.3), TimedNote(0.7, 69, 1, 1.1)]
        recovered = follow_bends(samples, notes, melody(samples, notes))
        self.assertEqual(len(recovered), 2)
        self.assertLessEqual(recovered[0].end, 0.7)

    def test_rise_cannot_swallow_a_chord_or_cross_silence(self):
        samples = pluck(np.linspace(0, 2, RATE))
        notes = [TimedNote(0.1, 69, 2, 0.32), TimedNote(0.34, 70, 1, 0.8),
                 TimedNote(0.34, 65, 2, 0.8)]
        pitch = melody(samples, notes)
        self.assertEqual(follow_bends(samples, notes, pitch), notes)
        pitch[35] = np.nan
        self.assertEqual(follow_bends(samples, notes[:1], pitch), notes[:1])

    def test_different_tuning_on_simultaneous_strings(self):
        time = np.arange(RATE) / RATE
        notes = [TimedNote(0.1, 57, 4, 0.9), TimedNote(0.1, 64, 2, 0.9)]
        samples = np.zeros_like(time)
        for midi in [57.24, 63.82]:
            phase = 2 * np.pi * time * 440 * 2 ** ((midi - 69) / 12)
            samples += sum(np.sin(h * phase) / h for h in range(1, 7))
        curves = string_pitch(samples, notes, melody(samples, notes))
        self.assertTrue(np.isnan(curves[:10]).all())
        self.assertTrue(np.isnan(curves[90:]).all())
        self.assertAlmostEqual(np.nanmedian(curves[:, 3]), 57.24, delta=0.05)
        self.assertAlmostEqual(np.nanmedian(curves[:, 1]), 63.82, delta=0.05)
        output = io.StringIO()
        write_string_pitch(csv.writer(output), notes, curves)
        rows = list(csv.DictReader(io.StringIO(output.getvalue())))
        self.assertEqual(len(rows), 160)
        self.assertEqual([row["string"] for row in rows[:2]], ["2", "4"])
        self.assertAlmostEqual(float(rows[80]["cents_from_midi"]), -18, delta=5)

    def test_string_pitch_requires_the_right_string_and_counts_missing_frames(self):
        contours = {s: {"time": [], "value": []} for s in range(1, 7)}
        for s, hz in [(2, 440), (4, 220)]:
            contours[s] = {"time": [0, 0.01], "value": [{"voiced": True, "frequency": hz}] * 2}
        curves = np.full((2, 6), np.nan)
        curves[0, [1, 3]] = [69, 57]
        curves[1, 2] = 69
        counts = pitch_score([TimedNote(0, 69, 2, 0.02)], curves, contours)
        self.assertEqual(counts["predicted_frames"], 3)
        self.assertEqual(counts["overlap_frames"], 4)
        self.assertEqual(counts["overlap_within_10"], 2)
        self.assertEqual(counts["fixed_overlap_within_10"], 2)


if __name__ == "__main__":
    unittest.main()
