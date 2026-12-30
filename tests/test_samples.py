from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from fretline.samples import ATTACK, NOTES, PERIOD, RATE, SLOT, load_bank, plucks, sustain, tuned_attack
from fretline.lead import LeadNote
from fretline.study import excerpts


class InstrumentTests(unittest.TestCase):
    def test_study_transcribes_once_then_moves_the_notes_with_the_audio(self):
        signal = np.sin(2 * np.pi * 220 * np.arange(3 * RATE) / RATE)
        pick = LeadNote(0.1, 57, 4, 1.3, (57,) * 120, 0, 0, 0)
        reply = LeadNote(2.2, 57, 3, 2.8, (57,) * 60, 0, 0, 0)
        selection = [("P1", "Vibrato", 2, 3), ("P1", "Vibrato", 0, 1)]
        with (patch("fretline.study.recording", return_value=signal),
              patch("fretline.study.lead.transcribe", return_value=[pick, reply]) as call):
            audio, notes = excerpts(None, None, selection)
        call.assert_called_once()
        self.assertEqual([(n.time, n.end, len(n.curve), n.string) for n in notes],
                         [(0.2, 0.8, 60, 3), (1.3, 2.2, 90, 4)])
        self.assertEqual(len(audio), round(2.4 * RATE))
        self.assertFalse(audio[RATE:RATE + RATE // 5].any())
        self.assertLessEqual(np.max(abs(audio)), 0.79)

    def test_chromatic_slots_follow_the_low_string_first(self):
        samples = np.zeros(NOTES * SLOT, np.float32)
        t = np.arange(RATE // 2) / RATE
        pick = np.sin(2 * np.pi * 220 * t)
        # The previous note is still ringing when the next note starts early.
        start = SLOT - 1120
        samples[start - 2400:start] = 0.12 * np.sin(2 * np.pi * 80 * np.arange(2400) / RATE)
        samples[start:start + len(t)] = pick
        bank = list(plucks(samples))
        self.assertEqual(len(bank), 138)
        self.assertEqual([bank[i][:2] for i in (0, 22, 23, -1)], [(6, 0), (6, 22), (5, 0), (1, 22)])
        self.assertLess(np.argmax(abs(bank[1][2]) > 0.5), 180)
        with self.assertRaisesRegex(ValueError, "four-second"):
            list(plucks(samples[:SLOT]))

    def test_tuned_attack_and_tail_follow_the_written_pitch(self):
        t = np.arange(RATE) / RATE
        wandering = 220 * 2 ** ((25 + 7 * np.sin(6 * np.pi * t)) / 1200)
        phase = (2 * np.pi / RATE) * np.cumsum(wandering)
        x = (np.sin(phase) + 0.25 * np.sin(2 * phase)) * np.exp(-2 * t)
        tuned = tuned_attack(x, 57)
        result = sustain(tuned, 57)
        self.assertEqual(len(result), ATTACK + PERIOD)
        self.assertLess(np.max(abs(result)), 1)
        # Measure positive crossings independently of the autocorrelation tracker.
        edges = np.flatnonzero((tuned[1:] >= 0) & (tuned[:-1] < 0))[4:-4]
        self.assertAlmostEqual((len(edges) - 1) * RATE / (edges[-1] - edges[0]), 220, delta=0.3)
        harmonics = abs(np.fft.rfft(result[ATTACK:]))
        self.assertEqual(harmonics.argmax(), 1)
        self.assertAlmostEqual(harmonics[2] / harmonics[1], 0.25, delta=0.02)
        self.assertLess(abs(result[ATTACK] - result[ATTACK - 1]), 0.02)

    def test_silence_and_partial_sample_sets_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "MIDI 57"):
            tuned_attack(np.zeros(RATE), 57)
        with self.assertRaisesRegex(ValueError, "sustain"):
            sustain(np.zeros(ATTACK), 57)
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "incomplete.npz"
            np.savez(path, waves=np.zeros((137, 3)), credit="Test")
            with self.assertRaisesRegex(ValueError, "each string"):
                load_bank(path)
