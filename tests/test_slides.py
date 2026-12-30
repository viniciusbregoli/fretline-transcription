import unittest

import numpy as np
from fretline import lead
from fretline.curves import melody
from fretline.expression_benchmark import waveform
from fretline.polyphony import TimedNote
from fretline.spectrum import RATE


def fret_run(distance, style="slide", midi=62, string=4):
    t = np.arange(RATE) / RATE
    motion = np.clip((t - .24) / .045, 0, abs(distance))
    if style == "slide":
        motion = np.round(motion)
        # A small pull against the direction of travel precedes a one-fret slide.
        if abs(distance) == 1:
            motion -= .08 * np.clip((t - .18) / .07, 0, 1) - .04 * np.clip((t - .2625) / .04, 0, 1)
    elif style in ("pluck", "overlap"):
        motion[:] = 0
    elif style == "vibrato":
        motion = .25 * np.sin(2 * np.pi * 5 * t)
    freq = 440 * 2 ** ((midi + np.sign(distance) * motion - 69) / 12)
    rng = np.random.default_rng(731)
    samples = waveform(t, freq, rng)
    middle = round((.24 + .045 * abs(distance) / 2) * RATE)
    if style in ("pluck", "overlap"):
        second = waveform(t[:-middle], freq[middle:] * 2 ** (distance / 12), rng)
        samples[middle:] = second if style == "pluck" else samples[middle:] + second
    samples = np.pad(.32 * samples, RATE // 10)
    at = round(.1 + middle / RATE, 2)
    picks = [TimedNote(.1, midi, string, at), TimedNote(at, midi + distance, string, 1.1)]
    return samples, picks


class SlideTests(unittest.TestCase):
    def test_both_directions_keep_the_pick_and_measured_landing(self):
        for distance in (-7, -3, -2, -1, 1, 2, 3, 7):
            with self.subTest(distance=distance):
                x, picks = fret_run(distance)
                voice = melody(x, picks)
                note, = lead.track(x, picks, voice)
                self.assertEqual((note.time, note.midi, note.string, note.slide), (.1, 62, 4, distance))
                self.assertEqual((note.bend, note.vibrato), (0, 0))
                self.assertAlmostEqual(note.curve[-9], note.midi + distance, delta=.06)
                self.assertGreater(note.end, 1)
                self.assertEqual(len(note.curve), round((note.end - note.time) * 100))
                # The sustained tail passes through the regular lead smoother.
                landing = np.flatnonzero(abs(voice[25:80] - (62 + distance)) < .25)[0]
                np.testing.assert_allclose(note.curve[15:15 + landing], voice[25:25 + landing], atol=.00051)

    def test_bend_vibrato_and_a_second_pick_keep_their_own_behavior(self):
        for style in ("smooth", "vibrato", "pluck", "overlap"):
            for distance in (-2, 2):
                x, picks = fret_run(distance, style)
                notes = lead.track(x, picks, melody(x, picks))
                self.assertFalse(any(n.slide for n in notes))
                if style == "pluck":
                    self.assertEqual([n.midi for n in notes], [62, 62 + distance])
                if style == "smooth" and distance == 2:
                    self.assertAlmostEqual(notes[0].bend, 200, delta=5)

    def test_slide_cannot_end_on_an_open_string_or_past_the_last_fret(self):
        for start, distance, string in [(62, -7, 3), (62, 7, 5), (62, 7, 4)]:
            x, picks = fret_run(distance, midi=start, string=string)
            note, = lead.track(x, picks, melody(x, picks))
            self.assertEqual(note.slide, distance)
            self.assertTrue(1 <= note.fret <= 22)
            self.assertTrue(1 <= note.fret + note.slide <= 22)
        x, picks = fret_run(-7, midi=47, string=6)
        self.assertFalse(any(n.slide for n in lead.track(x, picks, melody(x, picks))))

    def test_a_silent_gap_is_not_part_of_the_same_pluck(self):
        x, picks = fret_run(3)
        pitch = melody(x, picks)
        x[round(RATE * .34):round(RATE * .48)] = 0
        self.assertFalse(any(n.slide for n in lead.track(x, picks, pitch)))
