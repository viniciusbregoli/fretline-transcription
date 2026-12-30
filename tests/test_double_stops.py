import unittest
from unittest.mock import patch

import numpy as np

from fretline import double_stops
from fretline.curves import melody, string_pitch
from fretline.double_stop_benchmark import compare, examples, recorded_examples
from fretline.expression_benchmark import EXERCISES, pluck
from fretline.lead import LeadNote
from fretline.player import recording_data
from fretline.polyphony import TimedNote, decode
from fretline.spectrum import RATE
from test_neural import activations


def bent_pair(interval=2, *, delay=0, exercise=7):
    rng = np.random.default_rng(92)
    first, pitch = pluck(67, EXERCISES[exercise], False, rng)
    second, steady = pluck(67 + interval, EXERCISES[0], False, rng)
    audio = 0.45 * (np.pad(first, (delay * 160, 0))[:len(first)] + second)
    notes = [TimedNote(.2, 67 + interval, 1, 3.2), TimedNote((20 + delay) / 100, 67, 2, .6 + delay / 100)]
    return audio, notes, pitch, steady


class DoubleStopTests(unittest.TestCase):
    def test_two_picks_can_ring_together_despite_the_same_string_prediction(self):
        # Separating these pitches requires more than a four-fret span.
        y = activations((1, 43, 68, 1), (10, 43, 67, 1))
        self.assertEqual(decode(y, 1)[0].end, .2)
        first, second = decode(y, 1, pairs=True)
        self.assertNotEqual(first.string, second.string)
        self.assertEqual([first.time, second.time], [.02, .2])
        self.assertAlmostEqual(first.end, .86)

    def test_short_or_impossible_overlap_does_not_cost_an_attack(self):
        for notes in [((1, 12, 69, 1), (10, 45, 67, 1)),
                      ((1, 45, 40, 6), (10, 42, 44, 6)),
                      ((1, 45, 62, 2), (10, 42, 62, 2))]:
            y = activations(*notes)
            self.assertEqual(decode(y, 1, pairs=True), decode(y, 1))

    def test_bend_to_unison_then_release(self):
        x, notes, truth, held = bent_pair(delay=18)
        result = double_stops.follow(x, notes)
        self.assertEqual(len(result), 2)
        self.assertGreater(result[1].end, 3.15)
        self.assertEqual(result[1].midi, 67)
        curves = string_pitch(x, result, melody(x, result))
        self.assertGreater(np.mean(abs(curves[43:315, 1] - truth[5:277]) < .1), .9)
        self.assertGreater(np.mean(abs(curves[25:315, 0] - held[5:-5]) < .1), .9)
        self.assertFalse(np.isfinite(curves[:38, 1]).any())
        self.assertLess(curves[310, 1], 67.4)

    def test_returning_across_two_frets_keeps_one_attack_in_the_player(self):
        x, notes, _, _ = bent_pair(5)
        notes += [TimedNote(2.44, 68, 2, 2.62), TimedNote(2.62, 67, 2, 3.2)]
        result = double_stops.follow(x, notes)
        self.assertEqual(len(result), 2)
        data = recording_data(x, RATE, result, "Two voices")
        held, bend = data["notes"]
        self.assertEqual(held["bend"], 0)
        self.assertEqual(held["vibrato"], 0)
        self.assertAlmostEqual(bend["bend"], 200, delta=6)
        self.assertAlmostEqual(bend["vibrato"], 5.5, delta=.2)
        self.assertEqual(len(bend["curve"]), round(100 * bend["end"]) - 20)

    def test_new_pick_or_chord_is_not_part_of_a_returning_bend(self):
        x, notes, _, _ = bent_pair(5)
        next_chord = [TimedNote(2.44, 68, 2, 3.2), TimedNote(2.46, 67, 3, 3.2)]
        retained = double_stops.follow(x, notes + next_chord)
        self.assertEqual(retained[-2:], next_chord)
        self.assertLessEqual(retained[1].end, 2.44)
        attack, _ = pluck(68, EXERCISES[0], False, np.random.default_rng(93))
        x[round(2.24 * RATE):] += attack[:len(x) - round(2.24 * RATE)]
        repeat = TimedNote(2.44, 68, 2, 3.2)
        result = double_stops.follow(x, notes + [repeat])
        self.assertIn(repeat, result)
        self.assertLessEqual(result[1].end, repeat.time)
        chord = notes + [TimedNote(.2, 60, 3, 1.)]
        self.assertEqual(double_stops.follow(x, chord), chord)

    def test_no_bend_for_a_vibrato_or_silence(self):
        x, notes, _, _ = bent_pair(5, exercise=4)
        notes[1] = TimedNote(.2, 67, 2, 3.2)
        for audio in (x, np.zeros_like(x)):
            result = double_stops.follow(audio, notes)
            self.assertEqual([n.end for n in result], [3.2, 3.2])
            data = recording_data(audio, RATE, result, "Held")
            self.assertEqual([n["bend"] for n in data["notes"]], [0, 0])
            self.assertEqual(data["notes"][0]["vibrato"], 0)
            if audio is x:
                self.assertAlmostEqual(data["notes"][1]["vibrato"], 6, delta=.15)
            else:
                self.assertEqual(result, notes)

    def test_missing_frames_and_an_early_release_count_as_pitch_errors(self):
        _, x, picks, truth = next(examples())
        n = TimedNote(.2, 57, 3, 1.2)
        pitch = np.full((len(x) // 160, 6), 57.)
        count = compare(picks, truth, [n], pitch)
        self.assertEqual(count["exact_pair"], 0)
        self.assertEqual(count["first_frames"], 290)
        self.assertEqual(count["held_frames"], 290)
        self.assertEqual(count["first_within_10"], 95)
        self.assertEqual(count["held_within_10"], 0)

    def test_recorded_pair_mixes_a_second_string_and_excludes_missing_reference_frames(self):
        first, pitch = pluck(67, EXERCISES[7], False, np.random.default_rng(1))
        second, _ = pluck(60, EXERCISES[0], False, np.random.default_rng(2))
        pitch[40] = np.nan
        note = LeadNote(.2, 67, 2, 3.2, tuple(pitch), 200, 0, 0)
        with patch("fretline.double_stop_benchmark.recording", return_value=first), \
                patch("fretline.double_stop_benchmark.plucks", return_value=[(3, 5, second[3200:])]), \
                patch("fretline.double_stop_benchmark.lead.transcribe", return_value=[note]):
            name, x, picks, truth = next(recorded_examples(None, None))
        self.assertTrue(name.endswith("Bendings"))
        self.assertEqual([p.midi for p in picks], [67, 60])
        self.assertEqual([p.string for p in picks], [2, 3])
        self.assertAlmostEqual(max(abs(x)), .78)
        self.assertEqual(compare(picks, truth, [], None)["first_frames"], 239)
