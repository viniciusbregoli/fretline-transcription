import base64
import io
import json
import struct
import unittest
import wave

import numpy as np

from fretline.fingering import Note
from fretline.midi import performance, variable_length
from fretline.motion import motion
from fretline.player import compare, dynamics, render
from test_fretline import RATE, tone


class MotionTests(unittest.TestCase):
    def test_sustained_bend_and_vibrato(self):
        t = np.arange(100) / 100
        rise, rate = motion(200 * np.clip((t - 0.15) / 0.35, 0, 1), 0.01)
        self.assertEqual((rise, rate), (200, 0))
        rise, rate = motion(30 * np.sin(2 * np.pi * 6 * t), 0.01)
        self.assertEqual(rise, 0)
        self.assertAlmostEqual(rate, 6, delta=0.15)

    def test_gaps_and_jumps_are_not_bends(self):
        for curve in [np.zeros(100), np.r_[np.zeros(30), np.nan, np.full(30, 200)],
                      np.r_[np.zeros(30), np.full(30, 200)], np.array([30, 60])]:
            self.assertEqual(motion(curve, 0.01), (0, 0))


class PlayerTests(unittest.TestCase):
    def test_repeated_attack_resets_the_wheel_then_raises_it_before_note_on(self):
        notes = [dict(t=0, end=.2, string=3, midi=62, curve=[62] * 20),
                 dict(t=.2, end=.4, string=3, midi=62, curve=[None, None] + [64] * 8 + [62] * 10, prebend=199)]
        midi = performance(dict(notes=notes, hop=.01))
        self.assertIn(bytes([0x82, 62, 0, 0, 0xe2, 0, 64, 0, 0xe2, 0, 96, 0, 0x92, 62, 92]), midi)

    def test_long_slide_widens_only_its_own_pitch_wheel(self):
        notes = [dict(t=0, end=.2, string=2, midi=67, slide=-7, curve=[67] * 10 + [60] * 10),
                 dict(t=0, end=.2, string=3, midi=62, curve=[64] * 20)]
        midi = performance(dict(notes=notes, hop=.01))
        self.assertIn(bytes([0xb1, 6, 12]), midi)
        self.assertIn(bytes([0xb2, 6, 4]), midi)
        wheel = round(8192 * (1 - 7 / 12))
        self.assertIn(bytes([0xe1, wheel & 127, wheel >> 7]), midi)
        self.assertIn(bytes([0xe2, 0, 96]), midi)

    def test_lead_velocity_and_level_windows_stop_at_the_next_pick(self):
        t = np.arange(RATE) / RATE
        samples = np.sin(2 * np.pi * 200 * t) * np.where(t < .4, .25, 1)
        notes = [dict(t=0, end=.4, curve=[55] * 40, midi=55, string=3),
                 dict(t=.4, end=1, curve=[55] * 60, midi=55, string=3)]
        dynamics(samples, RATE, notes)
        self.assertEqual(notes[0]["levels"], [250] * 40)
        self.assertEqual(notes[1]["levels"], [1000] * 60)
        self.assertEqual([n["velocity"] for n in notes], [56, 112])
        midi = performance(dict(notes=notes, hop=.01))
        self.assertIn(bytes([0x92, 55, 56]), midi)
        self.assertIn(bytes([0x92, 55, 112]), midi)

    def test_two_strings_keep_separate_pitch_wheels_and_releases(self):
        notes = [{"t": 0, "end": 0.2, "string": 2, "midi": 62, "curve": [64] * 20},
                 {"t": 0, "end": 0.1, "string": 4, "midi": 55, "curve": [55] * 10}]
        midi = performance(dict(notes=notes, duration=0.3, hop=0.01, pitch=[]))
        self.assertIn(bytes([0x91, 62, 92, 0, 0x93, 55, 92]), midi)
        self.assertIn(bytes([0xe1, 0, 96, 0, 0xe3, 0, 64]), midi)
        self.assertLess(midi.index(bytes([0x83, 55, 0])), midi.index(bytes([0x81, 62, 0])))
        with self.assertRaises(ValueError):
            variable_length(-1)

    def test_midi_timing_and_wheel_reset(self):
        self.assertEqual(variable_length(128), bytes([129, 0]))
        notes = [{"t": 0, "midi": 69}, {"t": 0.2, "midi": 67}]
        midi = performance(dict(notes=notes, duration=0.4, hop=0.01, pitch=[71] * 20 + [None] * 20))
        self.assertEqual(midi[:4], b"MThd")
        self.assertEqual(struct.unpack(">I", midi[18:22])[0], len(midi) - 22)
        self.assertIn(bytes([20, 0xe0, 0, 96]), midi)
        self.assertIn(bytes([0x80, 69, 0, 0, 0xe0, 0, 64, 0, 0x90, 67, 92]), midi)
        self.assertTrue(midi.endswith(bytes([0xff, 0x2f, 0])))

    def test_self_contained_document_with_untrusted_filename(self):
        title = "a</script><script>alert(1)</script>"
        text = render(tone(), RATE, [Note(0.1, 57, 4)], title)
        self.assertNotIn(title, text)
        song, _ = json.JSONDecoder().raw_decode(text.split("const song=", 1)[1])
        self.assertEqual(song["title"], title)
        self.assertEqual(song["notes"][0]["fret"], 7)
        self.assertEqual(len(song["pitch"]), 100)
        self.assertEqual(base64.b64decode(song["midi"])[:4], b"MThd")
        with wave.open(io.BytesIO(base64.b64decode(song["audio"].split(",")[1]))) as wav:
            self.assertEqual(wav.getnframes(), RATE)

    def test_reference_is_used_once_per_pitch(self):
        notes = [Note(0.0, 59, 3), Note(0.04, 59, 3), Note(0.4, 57, 3)]
        reference = [Note(0.01, 62, 3), Note(0.01, 59, 4), Note(0.3, 57, 3)]
        self.assertEqual(compare(notes, reference), [dict(string=4, fret=9), None, None])
        self.assertEqual(len(reference), 3)

    def test_no_notes(self):
        with self.assertRaisesRegex(ValueError, "No guitar notes"):
            render(np.zeros(RATE), RATE, [], "Silence")
