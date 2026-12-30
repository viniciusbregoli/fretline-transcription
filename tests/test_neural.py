from importlib.util import find_spec
from pathlib import Path
import tempfile
import unittest

import numpy as np

from fretline.ensemble import combine
from fretline.network import KERNELS, LAYOUTS, PARTIALS, Network, load_model, predict
from fretline.neural_benchmark import score, targets, timed_annotations
from fretline.polyphony import TimedNote, decode
from fretline.spectrum import HOP, RATE, resample, spectrum
from test_fretline import track


def example_layers():
    rng = np.random.default_rng(4)
    layers = []
    channels = PARTIALS.shape[1] + 1
    for size, width in zip(KERNELS, [3, 3, 3, 3, 3, 8], strict=True):
        kernel = rng.normal(0, 0.1, size=(size, size, channels, width))
        layers.append((kernel.astype('f'), rng.random(width, dtype=np.float32)))
        channels = width
    return layers


def activations(*attacks):
    logits = np.full((50, 47, 8), -10.0, dtype=np.float32)
    for t, stop, midi, string in attacks:
        logits[t, midi - 40, 0] = 8
        logits[t:stop, midi - 40, 1] = 8
        logits[t:stop, midi - 40, string + 1] = 8
    return logits


class SpectrumTests(unittest.TestCase):
    def test_pitch_grid_at_common_sample_rates(self):
        for rate in [16000, 44100, 48000]:
            x = np.sin(2 * np.pi * 440 * np.arange(rate) / rate)
            features = spectrum(x, rate)
            self.assertEqual(features.shape, (1 + RATE // HOP, 648))
            self.assertEqual(features[20, :324].argmax(), (69 - 28) * 3)
            self.assertEqual(features[20, 324:].argmax(), (69 - 28) * 3)

    def test_resampling_suppresses_aliasing(self):
        t = np.arange(48000) / 48000
        low = resample(np.sin(2 * np.pi * 1000 * t), 48000)
        high = resample(np.sin(2 * np.pi * 12000 * t), 48000)
        self.assertGreater(low.std(), 0.69)
        self.assertLess(high[20:-20].std(), 0.01)

    def test_short_audio_and_silence(self):
        self.assertEqual(spectrum([], RATE).shape, (0, 648))
        self.assertFalse(spectrum(np.zeros(123), 44100).any())
        with self.assertRaises(ValueError):
            resample(np.ones(10), 8000)


class NetworkTests(unittest.TestCase):
    def test_ensemble_averages_before_decoding_and_keeps_all_training_players(self):
        with tempfile.TemporaryDirectory() as d:
            first, second, result = (Path(d) / name for name in ["first.npz", "second.npz", "both.npz"])
            arrays = {f"{key}{i}": value for i, layer in enumerate(example_layers())
                      for key, value in zip(("weight", "bias"), layer, strict=True)}
            profiles = np.full((2, 6), 0.2)
            np.savez(first, **arrays, training_players=["00", "01"])
            arrays["weight1"] *= -1
            np.savez(second, **arrays, training_players=["01", "02"], string_profiles=profiles)
            combine(first, second, result)
            with np.load(result) as data:
                self.assertEqual(data["training_players"].tolist(), ["00", "01", "02"])
            model = load_model(result)
            np.testing.assert_array_equal(model.string_profiles, profiles)
            features = np.random.default_rng(13).random((131, 648), dtype=np.float32)
            one, two = (predict(features, load_model(path)) for path in [first, second])
            self.assertFalse(np.allclose(one, two))
            np.testing.assert_allclose(predict(features, model), (one + two) / 2)
            with self.assertRaises(FileExistsError):
                combine(first, second, result)
            with self.assertRaisesRegex(ValueError, "individual networks"):
                combine(first, result, Path(d) / "nested.npz")
            np.savez(first, **arrays, string_profiles=profiles * 2, training_players=["00"])
            with self.assertRaisesRegex(ValueError, "matching string profiles"):
                combine(first, second, Path(d) / "conflict.npz")
            np.savez(first, **arrays)
            with self.assertRaisesRegex(ValueError, "training players"):
                combine(first, second, Path(d) / "missing.npz")

    def test_temporal_context_reaches_nine_frames_across_a_batch_boundary(self):
        layout = LAYOUTS["temporal"]
        layers = []
        channels = layout.partials.shape[1] + 1
        for i, size in enumerate(layout.kernels):
            kernel = np.zeros((size, size, channels, 8), dtype=np.float32)
            kernel[0, size // 2, 0, 0] = 1
            layers.append((kernel, np.zeros(8, dtype=np.float32)))
            channels = 8
        x = np.zeros((260, 648), dtype=np.float32)
        x[[119, 247], layout.partials[22, 0]] = 3
        logits = predict(x, Network(layers, "temporal"))
        np.testing.assert_array_equal(np.flatnonzero(logits[:, 22, 0]), [128, 256])
        self.assertEqual(logits[256, 22, 0], 1)

    def test_batch_boundaries_do_not_change_logits(self):
        features = np.random.default_rng(1).random((260, 648), dtype=np.float32)
        layers = example_layers()
        logits = predict(features, layers)
        self.assertEqual(logits.shape, (260, 47, 8))
        for i in [128, 256]:
            short = predict(features[i-12:i+12], layers)
            np.testing.assert_allclose(short[8:16], logits[i-4:i+4], atol=1e-6)
        self.assertEqual(predict(features[:0], layers).shape, (0, 47, 8))

    def test_invalid_shape_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            arrays = {f"{key}{i}": value for i, layer in enumerate(example_layers())
                      for key, value in zip(("weight", "bias"), layer, strict=True)}
            arrays["bias1"] = np.zeros(7)
            path = Path(d) / "bad.npz"
            np.savez(path, **arrays)
            with self.assertRaisesRegex(ValueError, "dimensions"):
                load_model(path)
            np.savez(path, architecture="other")
            with self.assertRaisesRegex(ValueError, "Unknown network"):
                load_model(path)
            np.savez(path, architecture="temporal")
            with self.assertRaisesRegex(ValueError, "Missing network"):
                load_model(path)

    @unittest.skipUnless(find_spec("torch"), "Requires PyTorch for export")
    def test_training_export_matches_framework(self):
        import torch
        from fretline.training import GuitarNetwork

        x = torch.rand(260, 648)
        net = GuitarNetwork()
        net(x[None])
        arrays = net.export(x)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "test.npz"
            np.savez(path, **arrays)
            logits = predict(x.numpy(), load_model(path))
        np.testing.assert_allclose(logits, net(x[None])[0].detach().numpy(), atol=1e-5)

    @unittest.skipUnless(find_spec("torch"), "Requires PyTorch for export")
    def test_temporal_release_training_and_eight_output_export(self):
        for architecture in ["temporal", "extended"]:
            with self.subTest(architecture=architecture):
                self.check_release_export(architecture)

    def check_release_export(self, architecture):
        import torch
        from fretline.training import GuitarNetwork, loss

        torch.manual_seed(3)
        net = GuitarNetwork(architecture)
        x = torch.rand(138, 648)
        y = targets(138, [TimedNote(0.1, 57, 4, 2.6)], releases=True)
        scores = net(x[None])
        loss(scores, torch.from_numpy(y[None])).backward()
        self.assertGreater(float(net.output.weight.grad[8].abs().sum()), 0)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / f"{architecture}.npz"
            np.savez(path, **net.export(x))
            model = load_model(path)
        self.assertEqual(model.architecture, architecture)
        self.assertEqual(model.layers[-1][1].shape, (8,))
        expected = net(x[None])[0, ..., :8].detach().numpy()
        np.testing.assert_allclose(predict(x.numpy(), model), expected, atol=1e-5)

    @unittest.skipUnless(find_spec("torch"), "Requires PyTorch for training")
    def test_equalization_preserves_silence_and_matches_both_spectral_windows(self):
        import torch
        from fretline.training import equalize

        torch.manual_seed(42)
        features = torch.ones(2, 3, 648)
        features[:, 0] = 0
        result = equalize(features)
        self.assertEqual(torch.count_nonzero(result[:, 0]).item(), 0)
        self.assertTrue((result >= 0).all())
        torch.testing.assert_close(result[..., :324], result[..., 324:])
        torch.testing.assert_close(result[:, 1], result[:, 2])
        self.assertFalse(torch.equal(result[0], result[1]))


class PolyphonyTests(unittest.TestCase):
    def test_six_string_chord_with_overlapping_sustains(self):
        pitches = [40, 47, 52, 56, 59, 64]
        logits = activations(*[(5 + i % 2, 30 + i, p, 6 - i) for i, p in enumerate(pitches)])
        notes = decode(logits, 1)
        by_pitch = sorted(notes, key=lambda n: n.midi)
        self.assertEqual([n.string for n in by_pitch], [6, 5, 4, 3, 2, 1])
        self.assertEqual([n.fret for n in by_pitch], [0, 2, 2, 1, 0, 0])
        self.assertEqual([n.end for n in by_pitch], [i * 0.02 for i in range(30, 36)])

    def test_impossible_pair_keeps_stronger_attack(self):
        logits = activations((5, 30, 40, 6), (5, 30, 41, 6))
        logits[5, 0, 0] = 3
        self.assertEqual(decode(logits, 1), [TimedNote(0.1, 41, 6, 0.6)])

    def test_reusing_a_string_stops_its_previous_note(self):
        logits = activations((5, 36, 41, 6), (20, 50, 42, 6))
        logits[9, 1, 1] = -10
        self.assertEqual(decode(logits, 0.75), [TimedNote(0.1, 41, 6, 0.4), TimedNote(0.4, 42, 6, 0.75)])

    def test_a_string_keeps_ringing_across_an_intervening_note_and_a_chord(self):
        logits = activations((1, 43, 69, 1), (5, 20, 50, 4), (10, 43, 67, 1), (10, 44, 45, 5))
        logits[6, 29, 1] = -10
        first, middle, bass, last = decode(logits, 1)
        self.assertEqual([first.string, middle.string, bass.string, last.string], [1, 4, 5, 2])
        self.assertEqual(first.end, .86)
        self.assertEqual(last.time, .2)

    def test_short_tails_and_repeated_picks_allow_string_reuse(self):
        for stop, pitch in [(11, 67), (43, 69)]:
            first, second = decode(activations((1, stop, 69, 1), (10, 43, pitch, 1)), 1)
            self.assertEqual((first.string, second.string), (1, 1))
            self.assertEqual(first.end, second.time)

    def test_peak_ties_short_noise_and_file_edges(self):
        logits = activations((0, 10, 41, 6), (12, 13, 40, 6), (49, 50, 42, 6))
        logits[1, 1, 0] = 8
        self.assertEqual(decode(logits, 0.98), [TimedNote(0, 41, 6, 0.2)])
        self.assertEqual(decode(logits[:0], 0), [])
        self.assertEqual(decode(activations(), 1), [])

    def test_annotation_duration_and_targets(self):
        row = track(2, 57, 0.02)
        row["data"][0]["duration"] = 0.08
        notes = timed_annotations({"annotations": [row]})
        self.assertEqual(notes, [TimedNote(0.02, 57, 4, 0.1)])
        y = targets(12, notes)
        np.testing.assert_allclose(y[:5, 17, 0], [0.65, 1, 0.65, 0.18, 0])
        np.testing.assert_allclose(y[:, 17, 5], y[:, 17, 1])
        self.assertEqual(y[:, :, 1].sum(), 4)
        with_end = targets(12, notes, releases=True)
        np.testing.assert_array_equal(with_end[..., :8], y)
        np.testing.assert_allclose(with_end[2:9, 17, 8], [0, .25, .7, 1, .7, .25, 0])

    def test_release_scoring_uses_the_same_onset_pairs(self):
        truth = [TimedNote(0, 60, 3, 0.12), TimedNote(0.2, 64, 2, 1.2)]
        estimated = [TimedNote(0.05, 60, 3, 0.18), TimedNote(0.2, 64, 2, 1.4)]
        result = score(truth, estimated)
        self.assertEqual(result["tabs"], 2)
        self.assertEqual(result["tabs_with_end"], 1)
        self.assertEqual(result["pitches_with_end"], 1)
