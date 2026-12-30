from dataclasses import replace
import unittest

import numpy as np

from fretline.bend_strings import check_strings
from fretline.calibrate import Profile
from fretline.curves import melody
from fretline.lead import LeadNote, track
from fretline.polyphony import TimedNote
from fretline.spectrum import RATE

STRETCH = (.014, .06, .275, .37, .8, 2.5)


def moving_string(midi, slope, seconds=.28, width=.14, height=1.8):
    t = np.arange(round(seconds * RATE)) / RATE
    motion = height * (.5 - .5 * np.cos(np.pi * np.clip((t - .04) / width, 0, 1)))
    speed = 2 ** (motion / 12)
    stiffness = np.log(2) / 600 * slope * 2 ** ((midi - 64) / 6)
    base = 440 * 2 ** ((midi - 69) / 12)
    y = np.zeros_like(t)
    for k in range(1, 17):
        frequency = base * k * np.sqrt(speed ** 2 + stiffness * (k ** 2 - 1))
        if frequency.max() < .46 * RATE:
            y += np.sin(2 * np.pi / RATE * np.cumsum(frequency)) * np.exp(-t * (.7 + .2 * k)) / k
    y *= np.clip((seconds - t) / .015, 0, 1)
    return np.pad(.3 * y, RATE // 10), midi + motion[::160]


class BendStringTests(unittest.TestCase):
    def test_pick_and_curve_stay_in_place_when_the_string_changes(self):
        x, _ = moving_string(62, STRETCH[2])
        events = [TimedNote(.1, 62, 2, .38)]
        pitch = melody(x, events)
        original, = track(x, events, pitch)
        self.assertEqual(original.fret, 3)
        automatic = np.array([STRETCH, np.array(STRETCH) * 1.08])
        for kwargs in (dict(profile=Profile(STRETCH)), dict(examples=automatic)):
            with self.subTest(kwargs=kwargs):
                result, = track(x, events, pitch, **kwargs)
                self.assertEqual(result, replace(original, string=3))
                self.assertEqual(result.fret, 7)

    def test_same_bend_can_come_from_different_strings(self):
        for string in (1, 2, 3, 4, 5):
            with self.subTest(string=string):
                x, v = moving_string(65, STRETCH[string - 1])
                event = LeadNote(.1, 65, 2, .38, tuple(v), 180, 0, 0)
                note, = check_strings(x, [event], Profile(STRETCH), None)
                self.assertEqual(note.string, string)

    def test_a_single_window_or_no_evidence_keeps_the_hand_choice(self):
        x, v = moving_string(62, STRETCH[2])
        n = LeadNote(.1, 62, 2, .38, tuple(v), 180, 0, 0)
        profile = Profile(STRETCH)
        for note in (replace(n, curve=n.curve[:15], end=.25), replace(n, bend=0),
                     replace(n, curve=(None,) * len(n.curve))):
            self.assertEqual(check_strings(x, [note], profile, None), [note])
        self.assertEqual(check_strings(np.zeros_like(x), [n], profile, None), [n])
        self.assertEqual(check_strings(x, [n], None, None), [n])
