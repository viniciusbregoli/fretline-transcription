import io
import json
from pathlib import Path
import tempfile
import unittest
import wave
from zipfile import ZipFile

import numpy as np

from fretline.audio import Note, candidates, detect, features, fit, lowest, predict, read_audio, transcribe
from fretline.benchmark import annotations, evaluate, matches, train
from fretline.fingering import assign_frets

RATE = 16000


def tone(hz=220):
    samples = np.zeros(RATE)
    samples[1600:8000] = 0.4 * np.sin(2 * np.pi * hz * np.arange(6400) / RATE)
    return samples


def pluck(pitch_offset):
    time = np.arange(RATE) / RATE
    phase = 2 * np.pi * np.cumsum(440 * 2 ** (pitch_offset / 12)) / RATE
    tone = sum(np.sin(n * phase) / n for n in range(1, 7))
    return np.pad(0.4 * np.exp(-2 * time) * tone, RATE // 10)


def wav_bytes(samples):
    output = io.BytesIO()
    with wave.open(output, "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(RATE)
        stream.writeframes((samples * 32767).astype("<i2").tobytes())
    return output.getvalue()


def track(source, pitch, time=0.1):
    return {"namespace": "note_midi", "annotation_metadata": {"data_source": source},
            "data": [{"time": time, "value": pitch}]}


class AudioTests(unittest.TestCase):
    def test_silence_and_empty_input(self):
        self.assertEqual(detect(np.zeros(RATE), RATE), [])
        self.assertEqual(detect(np.zeros(0), RATE), [])

    def test_attack_without_false_release(self):
        for hz, midi in [(110, 45), (220, 57), (440, 69)]:
            samples, rate = read_audio(io.BytesIO(wav_bytes(tone(hz))))
            [(onset, pitch)] = detect(samples, rate)
            self.assertAlmostEqual(onset, 0.1, delta=0.02)
            self.assertEqual(pitch, midi)

    def test_pitch_motion_keeps_the_original_attack(self):
        time = np.arange(RATE) / RATE
        bend = 2 * np.clip(time / 0.15, 0, 1)
        vibrato = 0.6 * np.sin(2 * np.pi * 6 * time)
        for curve in [bend, vibrato, 2 * np.clip((time - 0.12) / 0.3, 0, 1) + vibrato / 2]:
            samples = pluck(curve)
            unfiltered = detect(samples, RATE)
            self.assertGreater(len(unfiltered), 1)
            self.assertEqual(detect(samples, RATE, suppress_retriggers=True), unfiltered[:1])
            self.assertEqual(unfiltered[0][1], 69)

    def test_repeated_pick_on_a_ringing_note(self):
        samples = pluck(np.zeros(RATE))
        samples[RATE // 2:] += samples[:-RATE // 2].copy()
        first, second = detect(samples, RATE, suppress_retriggers=True)
        self.assertEqual((first[1], second[1]), (69, 69))
        self.assertAlmostEqual(second[0] - first[0], 0.5, delta=0.02)

    def test_second_batch(self):
        samples = np.r_[np.zeros(3 * RATE), tone()]
        [(onset, pitch)] = detect(samples, RATE)
        self.assertAlmostEqual(onset, 3.1, delta=0.02)
        self.assertEqual(pitch, 57)

    def test_fret_boundaries(self):
        self.assertEqual(lowest(64), 1)
        self.assertEqual(Note(0, 64, 2).fret, 5)
        self.assertEqual(candidates(40).tolist(), [6])
        self.assertEqual(candidates(86).tolist(), [1])
        self.assertEqual(candidates(87).tolist(), [])

    def test_impossible_predicted_string_is_masked(self):
        x = features(tone(), RATE, 0.1, 57)
        weights = fit([x], [1])
        self.assertIn(predict(57, x, weights), candidates(57))
        self.assertNotIn(1, candidates(57))

    def test_learned_string_for_same_pitch(self):
        x = features(tone(), RATE, 0.1, 57)
        weights = fit([x], [4])
        [note] = transcribe(tone(), RATE, weights)
        self.assertEqual((note.midi, note.string, note.fret), (57, 4, 7))


class FingeringTests(unittest.TestCase):
    def test_later_notes_change_an_ambiguous_first_position(self):
        events = [(0.1, 64), (0.2, 86)]
        scores = np.zeros((2, 6))
        scores[0, 1] = 0.1
        self.assertEqual(assign_frets(events[:1], scores[:1]), [Note(0.1, 64, 2)])
        self.assertEqual(assign_frets(events, scores), [Note(0.1, 64, 5), Note(0.2, 86, 1)])

    def test_acoustic_evidence_can_favor_an_open_string(self):
        events = [(0.1, 64)]
        scores = np.array([[1., 0., 0., 0., 0., 0.]])
        self.assertEqual(assign_frets(events, scores, 0), [Note(0.1, 64, 2)])
        self.assertEqual(assign_frets(events, scores), [Note(0.1, 64, 1)])

    def test_only_playable_positions_are_returned(self):
        scores = np.zeros((2, 6))
        scores[0, 0] = scores[1, 5] = 100
        notes = assign_frets([(0, 40), (1, 86)], scores)
        self.assertEqual([(n.string, n.fret) for n in notes], [(6, 0), (1, 22)])
        self.assertEqual(assign_frets([], np.empty((0, 6))), [])

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            assign_frets([(0, 87)], np.zeros((1, 6)))
        with self.assertRaises(ValueError):
            assign_frets([(0, 64), (1, 65)], np.zeros((1, 6)))
        for weight in [-1, np.nan, np.inf]:
            with self.assertRaises(ValueError):
                assign_frets([(0, 64)], np.zeros((1, 6)), weight)


class BenchmarkTests(unittest.TestCase):
    def test_string_order_rounding_and_range(self):
        data = {"annotations": [track("5", 64.2, 1), track(0, 40), track(0, 70), {"namespace": "chord"}]}
        self.assertEqual(annotations(data), [Note(0.1, 40, 6), Note(1, 64, 1)])

    def test_pitch_and_string_are_separate_scores(self):
        truth = [Note(0.30, 59, 3)]
        predictions = [Note(0.25, 59, 2), Note(0.351, 59, 3)]
        self.assertEqual(matches(truth, predictions), 1)
        self.assertEqual(matches(truth, predictions, tab=True), 0)

    def test_duplicates_cannot_inflate_score(self):
        n = Note(1.0, 64, 1)
        self.assertEqual(matches([n], [n, n]), 1)
        self.assertEqual(matches([n, n], [n]), 1)
        self.assertEqual(matches([n], [Note(1, 65, 1)]), 0)

    def test_training_excludes_evaluation_players(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with ZipFile(root / "annotation.zip", "w") as labels, ZipFile(root / "audio_mono-mic.zip", "w") as audio:
                for player, source in [("00", 2), ("04", 3), ("05", 3)]:
                    labels.writestr(f"{player}_solo.jams", json.dumps({"annotations": [track(source, 57)]}))
                    audio.writestr(f"{player}_solo_mic.wav", wav_bytes(tone()))
            weights, pitch_only = train(root)
            result = evaluate(root, "04", weights, pitch_only)
            self.assertEqual(result["note_f1"], 1.0)
            self.assertEqual(result["tab_f1"], 0.0)
            self.assertEqual(result["counts"]["learned"], 0)
            self.assertEqual(result["counts"]["pitch_only"], 0)
            self.assertEqual(result["counts"]["lowest"], 1)
            self.assertEqual(result["acoustic_tab_f1"], 0.0)
            self.assertEqual(result["hand_tab_f1"], 1.0)
            known = result["known_pitch_and_onset"]
            self.assertEqual(known["hand_accuracy"], 1.0)
            self.assertEqual(known["combined_accuracy"], 0.0)
            hand_only = evaluate(root, "04", weights, pitch_only, acoustic_weight=0)
            self.assertEqual(hand_only["tab_f1"], result["hand_tab_f1"])
