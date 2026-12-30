from collections import Counter
import unittest
from unittest.mock import patch

import numpy as np

from fretline.expression_benchmark import EXERCISES, boundaries, markers, pluck, score, shifted_boundaries
from fretline.lead import LeadNote
from fretline.quick_benchmark import evaluate, measure_motion, pulses
from fretline.spectrum import RATE


class ExpressionBenchmarkTests(unittest.TestCase):
    def test_pulse_benchmark_reports_rate_and_only_scores_constant_depth(self):
        totals = pulses(446, trials=8)
        self.assertGreater(totals["steady"]["matches"], 5)
        self.assertIn("depth_error_cents", totals["steady"])
        self.assertNotIn("depth_error_cents", totals["growing"])
        self.assertIn("rate_error_hz", totals["growing"])
        for kind in ("tremolo", "trill", "beating", "single"):
            self.assertEqual(totals[kind], dict(clips=8, markers=0))

    def test_quick_motion_counts_missing_frames_and_aligns_a_late_pick(self):
        note = LeadNote(.12, 62, 3, .15, (62., None, 63.), 98, 0, 0)
        counts = Counter()
        truth = [62, 62, 62, 62.5, 63, 63, 63, 63]
        measure_motion(counts, truth, 1, note)
        measure_motion(counts, truth, 1, None)
        self.assertEqual(counts, dict(frames=8, tracked=2, within_5_cents=2, height_error_cents=2))

    def test_quick_benchmark_counts_controls_and_offsets_separately(self):
        totals = evaluate(446, pitches=(62,), offset=1)
        for kind in ["bend", "release"]:
            self.assertEqual(totals[kind]["clips"], 30)
            self.assertGreater(totals[kind]["within_20"], 15)
            self.assertLessEqual(totals[kind]["matches"], totals[kind]["markers"])
        for kind in ["slide", "jump", "pick", "vibrato"]:
            self.assertEqual(totals[kind], dict(clips=30, markers=0))

    def test_only_smooth_bends_suppress_the_higher_proposal(self):
        totals = boundaries(pitches=(50,))
        self.assertEqual(totals["bend"], dict(candidates=18, merged=18, complete=18))
        for kind in ("pick", "change", "slide", "overlap"):
            self.assertEqual(totals[kind], dict(candidates=18, merged=0))

    def test_shifted_proposals_count_each_condition(self):
        totals = shifted_boundaries(trials=2)
        for mode in ("dry", "room"):
            self.assertEqual(sum(c["candidates"] for c in totals[mode].values()), 10)
            self.assertEqual(totals[mode]["pick"]["merged"], 0)

    def test_combined_exercise_bends_and_returns_at_known_times(self):
        samples, truth = pluck(60, EXERCISES[-1], False, np.random.default_rng(17))
        self.assertEqual(len(samples), round(3.4 * RATE))
        self.assertEqual(len(truth), 300)
        self.assertAlmostEqual(truth[:20].mean(), 60, delta=0.05)
        self.assertAlmostEqual(truth[80:180].mean(), 62, delta=0.05)
        self.assertAlmostEqual(truth[-20:].mean(), 60, delta=0.05)

    def test_counts_missing_curves_and_extra_markers(self):
        truth = np.full(300, 60.0)
        note = dict(t=0.2, midi=60, curve=[60] * 50 + [None] * 250, bend=92, vibrato=0)
        counts = score(60, EXERCISES[5], truth, [note, dict(note, t=1.1)])
        self.assertEqual(counts["attacks"], 2)
        self.assertEqual(counts["matches"], 1)
        self.assertEqual(counts["bend_detected"], 2)
        self.assertEqual(counts["bend_matches"], 1)
        self.assertEqual(counts["bend_absolute_error"], 8)
        self.assertEqual(counts["frames"], 290)
        self.assertEqual(counts["within_10"], 45)
        self.assertEqual(score(60, EXERCISES[0], truth, [])["within_10"], 0)

    def test_elapsed_seconds_count_overlapping_voices_once(self):
        notes = [dict(t=0, curve=[60, 61, 62, None], bend=190, vibrato=0),
                 dict(t=0.01, curve=[50, 50, None], bend=0, vibrato=0)]
        with patch("fretline.expression_benchmark.predictions", return_value=[("standard", notes)]):
            result = markers(np.zeros(640), None)
        self.assertEqual(result["standard"], dict(notes=2, voiced_seconds=0.03, bend=1, vibrato=0))
