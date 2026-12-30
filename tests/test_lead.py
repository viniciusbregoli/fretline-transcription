import csv
import io
import json
import unittest

import numpy as np

from fretline.__main__ import write_string_pitch
from fretline.curves import melody
from fretline.lead import contours, expression, trace, track
from fretline.player import recording_data
from fretline.polyphony import TimedNote
from fretline.quick_benchmark import pluck as quick_pluck
from fretline.quick_benchmark import pulse_train, render, tension_note
from fretline.spectrum import RATE
from test_fretline import pluck


class LeadTests(unittest.TestCase):
    def test_prebend_releases_onto_the_fretted_note_without_another_pick(self):
        for midi, steps, width in ((51, 1, .48), (62, 2, .14), (69, 3, .26)):
            x, picks, truth = tension_note("prebend", midi, steps, width, 1, .32, np.random.default_rng(27))
            pitch = melody(x, picks)
            for proposed in (picks, picks[:1]):
                note, = track(x, proposed, pitch)
                self.assertEqual((note.midi, note.bend, note.slide), (midi, 0, 0))
                self.assertGreater(note.fret, 0)
                self.assertAlmostEqual(note.prebend, 100 * steps, delta=8)
                self.assertAlmostEqual(note.curve[6], truth[6], delta=.06)
                self.assertAlmostEqual(note.curve[-10], midi, delta=.06)
                rendered, = recording_data(x, RATE, [note], "Release")["notes"]
                self.assertEqual(rendered["prebend"], note.prebend)

    def test_descending_frets_new_picks_and_returns_are_not_prebends(self):
        for kind in ("slide", "pick", "bend", "vibrato"):
            x, picks, _ = tension_note(kind, 62, 2, .14, 2, .32, np.random.default_rng(27))
            notes = track(x, picks, melody(x, picks))
            self.assertFalse(any(n.prebend for n in notes))
            if kind == "pick":
                self.assertEqual([n.midi for n in notes], [64, 62])

    def test_prebend_needs_a_fretted_landing_and_audible_transition(self):
        for midi, mute in ((40, False), (55, True)):
            x, picks, _ = tension_note("prebend", midi, 1, .14, 1, .32, np.random.default_rng(27))
            pitch = melody(x, picks)
            if mute:
                x[round(.45 * RATE):round(.53 * RATE)] = 0
            self.assertFalse(any(n.prebend for n in track(x, picks, pitch)))

    def test_short_vibrato_needs_two_smooth_cycles_on_the_waveform(self):
        for kind in ["steady", "growing", "single", "trill", "tremolo", "beating"]:
            with self.subTest(kind=kind):
                x, duration = pulse_train(kind, 64, 7.5, .24, 0, False, np.random.default_rng(405))
                events = [TimedNote(.1, 64, 3, .1 + duration)]
                note, = track(x, events, melody(x, events))
                if kind in ("steady", "growing"):
                    self.assertAlmostEqual(note.vibrato, 7.5, delta=.2)
                    self.assertAlmostEqual(note.depth, 24, delta=3)
                    self.assertLess(len(note.curve), 36)
                else:
                    self.assertEqual((note.vibrato, note.depth), (0, 0))

    def test_short_vibrato_rejects_a_periodic_trace_over_an_unrelated_pluck(self):
        voice, duration = pulse_train("steady", 64, 7.5, .24, 0, False, np.random.default_rng(405))
        other, _ = pulse_train("steady", 61, 7.5, .24, 0, False, np.random.default_rng(405))
        events = [TimedNote(.1, 64, 3, .1 + duration)]
        note, = track(other, events, melody(voice, events))
        self.assertEqual((note.vibrato, note.depth), (0, 0))

    def test_fast_release_tracks_the_turn_without_flattening_the_peak(self):
        for midi, string in [(45, 6), (62, 3)]:
            with self.subTest(midi=midi):
                samples, truth = render("release", midi, 2, .16, False, np.random.default_rng(117))
                events = [TimedNote(.1, midi, string, .26)]
                note, = track(samples, events, melody(samples, events))
                self.assertAlmostEqual(note.bend, 200, delta=4)
                self.assertEqual(note.time, .1)
                np.testing.assert_allclose(note.curve[2:14], truth[2:-2], atol=.04)

    def test_short_bend_keeps_the_original_fret_and_one_continuous_pitch(self):
        samples = quick_pluck("bend", 62, 3, .16, False, np.random.default_rng(117))
        first = TimedNote(.1, 62, 3, .18)
        top = TimedNote(.18, 65, 3, .26)
        for events in ([], [top], [first, top], [TimedNote(.1, 63, 3, .26)]):
            with self.subTest(events=events):
                notes = track(samples, events, melody(samples, events))
                self.assertEqual(len(notes), 1)
                note = notes[0]
                self.assertEqual(note.midi, 62)
                self.assertAlmostEqual(note.time, .1, delta=.02)
                self.assertAlmostEqual(note.bend, 300, delta=8)
                self.assertGreaterEqual(note.fret, 0)
                self.assertGreater(max(note.curve) - min(note.curve), 2.9)

    def test_short_bend_requires_a_continuous_waveform(self):
        events = [TimedNote(.1, 62, 3, .26)]
        smooth = quick_pluck("bend", 62, 3, .16, False, np.random.default_rng(117))
        pitch = melody(smooth, events)
        for kind in ("slide", "pick", "jump"):
            with self.subTest(kind=kind):
                samples = quick_pluck(kind, 62, 3, .16, False, np.random.default_rng(117))
                self.assertFalse(any(n.bend for n in track(samples, events, pitch)))

    def test_an_interpolated_gap_after_a_fret_change_is_not_a_bend(self):
        pitch = np.array([78.19, 78.79, 79.05] + [79.08] * 16)
        t = np.arange(len(pitch) * 160) / RATE
        samples = np.sin(2 * np.pi * 440 * 2 ** ((79.08 - 69) / 12) * t)
        notes = track(samples, [TimedNote(0, 79, 1, .19)], pitch)
        self.assertEqual([n.bend for n in notes], [0])

    def test_a_higher_detection_inside_a_bend_keeps_the_earlier_pick(self):
        t = np.arange(RATE) / RATE
        for size in (1, 2, 3):
            samples = pluck(size * np.clip((t - .13) / .14, 0, 1))
            events = [TimedNote(.1, 69, 1, .3), TimedNote(.3, 69 + size, 2, 1.1)]
            notes = track(samples, events, melody(samples, events))
            self.assertEqual([(n.time, n.midi, n.string) for n in notes], [(.1, 69, 1)])
            self.assertAlmostEqual(notes[0].end, 1.1, delta=.02)
            self.assertAlmostEqual(notes[0].bend, size * 100, delta=5)

    def test_a_fast_change_to_the_next_fret_retains_both_notes(self):
        t = np.arange(RATE) / RATE
        samples = pluck(np.clip((t - .18) / .04, 0, 1))
        events = [TimedNote(.1, 69, 1, .3), TimedNote(.3, 70, 1, 1.1)]
        notes = track(samples, events, melody(samples, events))
        self.assertEqual([(n.time, n.midi) for n in notes], [(.1, 69), (.3, 70)])

    def test_a_rise_after_silence_does_not_extend_the_previous_note(self):
        t = np.arange(RATE) / RATE
        samples = pluck(2 * np.clip((t - .43) / .14, 0, 1))
        events = [TimedNote(.1, 69, 1, .28), TimedNote(.6, 71, 2, 1.1)]
        pitch = melody(samples, events)
        pitch[28:40] = np.nan
        notes = track(samples, events, pitch)
        self.assertEqual([n.time for n in notes], [.1, .6])
        self.assertAlmostEqual(notes[0].end, .28)

    def test_an_abrupt_waveform_change_keeps_the_attack_under_a_smooth_pitch_estimate(self):
        t = np.arange(RATE) / RATE
        samples = pluck(2 * np.clip((t - .13) / .14, 0, 1))
        events = [TimedNote(.1, 69, 1, .3), TimedNote(.3, 71, 1, 1.1)]
        pitch = melody(samples, events)
        # Keep the level, interrupt only the phase.
        samples[round(.3 * RATE):] *= -1
        notes = track(samples, events, pitch)
        self.assertEqual([n.time for n in notes], [.1, .3])

    def test_bend_returns_to_pitch_without_a_second_pick(self):
        t = np.arange(RATE) / RATE
        rise = np.clip((t - 0.1) / 0.2, 0, 1)
        fall = np.clip((t - 0.58) / 0.28, 0, 1)
        samples = pluck(2 * (rise - fall))
        events = [TimedNote(0.1, 69, 1, 0.34), TimedNote(0.89, 69, 1, 1.1)]
        notes = track(samples, events, melody(samples, events))
        self.assertEqual(len(notes), 1)
        self.assertAlmostEqual(notes[0].end, 1.1, delta=0.02)
        self.assertAlmostEqual(notes[0].bend, 200, delta=5)
        self.assertEqual(notes[0].vibrato, 0)
        self.assertAlmostEqual(notes[0].curve[45], 71, delta=0.02)
        self.assertAlmostEqual(notes[0].curve[95], 69, delta=0.02)

    def test_a_fresh_pick_starts_a_new_note_even_on_the_same_pitch(self):
        samples = pluck(np.zeros(RATE))
        samples = np.r_[samples[:RATE // 2], samples[RATE // 10:]]
        events = [TimedNote(0.1, 69, 1, 0.24), TimedNote(0.5, 69, 1, 1.5)]
        pitch = melody(samples, events)
        pitch[40:50] += np.linspace(0.45, 0, 10)
        notes = track(samples, events, pitch)
        self.assertEqual(len(notes), 2)
        self.assertEqual(notes[0].end, notes[1].time)
        self.assertEqual(notes[1].time, 0.5)

    def test_an_undetected_high_pluck_gets_a_playable_string(self):
        samples = pluck(np.full(RATE, 16))
        notes = track(samples, [], melody(samples, []))
        self.assertEqual(len(notes), 1)
        self.assertEqual((notes[0].midi, notes[0].string, notes[0].fret), (85, 1, 21))
        self.assertEqual(track(np.zeros(RATE), [], np.full(100, np.nan)), [])
        self.assertEqual(track(np.array([]), [], np.array([])), [])

    def test_a_few_missing_frames_and_a_fading_harmonic_do_not_break_a_note(self):
        pitch = np.full(90, 61.0)
        pitch[14:16] = np.nan
        pitch[45:55] = 73.05
        pitch[64:75] = np.nan
        midi, values = trace(pitch, np.exp(-np.arange(90) / 45), 61, 3)
        self.assertEqual(midi, 61)
        self.assertEqual(len(values), 64)
        self.assertEqual(values[14], 61.0)
        self.assertAlmostEqual(values[50], 61.05)

    def test_out_of_range_bend_and_short_transient_cannot_extend_a_note(self):
        _, values = trace(np.r_[np.full(12, 64), np.full(40, 69)], np.ones(52), 64, 1)
        self.assertEqual(len(values), 12)
        self.assertIsNone(trace(np.full(4, 64.0), np.ones(4), 64, 1))

    def test_fast_release_keeps_the_tail_without_stepping_to_a_lower_pitch(self):
        pitch = np.r_[np.full(15, 50), np.linspace(50, 53.4, 22), np.full(35, 53.4),
                      53.1, 52.7, 52.3, 51.8, 51.5, 50.85, 50.25, np.full(30, 50)]
        full = np.r_[pitch, np.full(25, 49)]
        _, values = trace(full, np.ones(len(full)), 50, 6)
        self.assertEqual(len(values), len(pitch))
        self.assertAlmostEqual(values[-1], 50)

    def test_vibrato_rate_and_depth_even_after_a_straight_attack(self):
        t = np.arange(400) / 100
        for hz, depth in [(1.2, 8), (4, 9), (6, 26)]:
            with self.subTest(hz=hz):
                pitch = 69 + depth / 100 * np.sin(2 * np.pi * hz * t)
                pitch[:90] = 69
                bend, rate, measured = expression(pitch, 69, np.ones(len(t)))
                self.assertEqual(bend, 0)
                self.assertAlmostEqual(rate, hz, delta=0.15)
                self.assertAlmostEqual(measured, depth, delta=2)

    def test_drift_silence_and_quiet_tail_do_not_create_markers(self):
        t = np.arange(360) / 100
        envelope = np.where(t < 1, 1.0, 0.005)
        pitch = np.where(t < 1, 69, 70 + 0.2 * np.sin(2 * np.pi * 6 * t))
        self.assertEqual(expression(pitch, 69, envelope), (0, 0, 0))
        for curve in [69 + 0.25 * np.exp(-t), 69 + 0.37 * t / 4, np.full_like(t, 69)]:
            self.assertEqual(expression(curve, 69, np.ones(len(t))), (0, 0, 0))

    def test_csv_and_player_keep_the_detected_voice_and_depth(self):
        t = np.arange(RATE) / RATE
        samples = pluck(0.2 * np.sin(2 * np.pi * 6 * t))
        notes = [TimedNote(0.1, 81, 1, 0.3), TimedNote(0.1, 69, 2, 0.32)]
        result = track(samples, notes, melody(samples, notes))
        self.assertEqual([n.string for n in result], [2])
        data = recording_data(samples, RATE, result, "Vibrato")
        json.dumps(data, allow_nan=False)
        self.assertTrue(data["lead"])
        note = data["notes"][0]
        self.assertAlmostEqual(note["vibrato"], 6, delta=0.15)
        self.assertAlmostEqual(note["depth"], 20, delta=3)
        self.assertEqual(note["curve"], list(result[0].curve))
        out = io.StringIO()
        write_string_pitch(csv.writer(out), result, contours(result))
        rows = list(csv.DictReader(io.StringIO(out.getvalue())))
        self.assertEqual(len(rows), len(note["curve"]))
        self.assertEqual({row["string"] for row in rows}, {"2"})
        self.assertGreater(max(float(r["cents_from_midi"]) for r in rows if r["hz"]), 16)
