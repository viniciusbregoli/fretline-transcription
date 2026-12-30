import base64
import csv
from importlib.util import find_spec
import io
from pathlib import Path
import tempfile
import unittest

import numpy as np

from fretline.audio import read_audio
from fretline.calibrate import calibrate
from fretline.network import KERNELS, PARTIALS
from fretline.player import document, recording_data
from fretline.polyphony import TimedNote, transcribe
from fretline.studio import package
from test_calibration import STRETCH, pluck, six_strings
from test_fretline import RATE, tone, wav_bytes


def fundamental_model():
    """A deterministic network that responds to the central fundamental bin."""
    layers = []
    channels = PARTIALS.shape[1] + 1
    for i, size in enumerate(KERNELS):
        width = 8 if i == len(KERNELS) - 1 else 32
        weights = np.zeros((size, size, channels, width), dtype=np.float32)
        bias = np.zeros(width, dtype=np.float32)
        if i == 0:
            weights[0, 0, 7, 0] = 1
        elif i < len(KERNELS) - 1:
            weights[1, 1, 0, 0] = 1
        else:
            weights[0, 0, 0, :2] = 18
            bias[:2] = -27
            bias[4] = 2
        layers.append((weights, bias))
        channels = width
    return layers


def fixture():
    lead = [TimedNote(0.1, 57, 4, 0.5)]
    rhythm = [TimedNote(0.1, 60, 3, 0.6), TimedNote(0.1, 64, 2, 0.5)]
    song = recording_data(tone(), RATE, lead, "Initial take", lead)
    song["part"] = "Solo"
    song["partner"] = recording_data(tone(330), RATE, rhythm, "Rhythm take", rhythm)
    song["partner"]["part"] = "Rhythm"
    return song


class EmbeddingTests(unittest.TestCase):
    def test_only_studio_includes_the_weights(self):
        model = fundamental_model()
        data = fixture()
        first = package(model)["layers"][0]["weights"]
        self.assertNotIn(first, document(data))
        self.assertIn(first, document(data, model))

    def test_reject_incompatible_channels(self):
        model = fundamental_model()
        model[0] = (model[0][0][..., :3], model[0][1][:3])
        with self.assertRaisesRegex(ValueError, "groups of eight"):
            package(model)


@unittest.skipUnless(find_spec("playwright"), "Requires Playwright")
class StudioTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from playwright.sync_api import sync_playwright

        driver = sync_playwright().start()
        cls.addClassCleanup(driver.stop)
        cls.browser = driver.chromium.launch(headless=True, args=["--mute-audio"])
        cls.addClassCleanup(cls.browser.close)
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.model = fundamental_model()
        cls.path = Path(folder.name) / "studio.html"
        cls.path.write_text(document(fixture(), cls.model))

    def setUp(self):
        self.errors = []
        self.page = self.browser.new_page(offline=True)
        self.addCleanup(self.page.close)
        self.page.on("pageerror", lambda error: self.errors.append(str(error)))
        self.page.on("request", lambda request: self.errors.append(request.url)
                     if request.url.startswith(("http:", "https:")) else None)
        self.page.goto(self.path.as_uri())
        self.page.wait_for_function("audio.readyState >= 2")

    def tearDown(self):
        self.assertEqual(self.errors, [])

    def test_each_part_preserves_edits_and_time(self):
        p = self.page
        p.keyboard.press("e")
        p.keyboard.press("3")
        p.keyboard.press("Escape")
        for key, part, mix in [("v", "Solo", "both"), ("r", "Rhythm", "both"),
                               ("4", "Rhythm", "other"), ("r", "Solo", "other"), ("3", "Solo", "single")]:
            p.keyboard.press(key)
            p.wait_for_function("audio.readyState>=2")
            self.assertEqual(p.evaluate("[song.part,mix]"), [part, mix])
            self.assertAlmostEqual(p.evaluate("audio.currentTime"), 0.1, delta=0.002)
        self.assertEqual(p.evaluate("notes[0].string"), 3)
        p.keyboard.press("Control+z")
        self.assertEqual(p.evaluate("notes[0].string"), 4)

    def test_offline_wav_import_matches_python_and_saves_only_the_new_recording(self):
        p = self.page
        envelope = np.exp(-((np.arange(RATE) / RATE - 0.3) / 0.08) ** 2)
        data = wav_bytes(tone(440) * envelope)
        samples, rate = read_audio(io.BytesIO(data))
        expected = transcribe(samples, rate, self.model)
        self.assertTrue(expected)
        p.keyboard.press("Control+o")
        self.assertEqual(p.evaluate("document.activeElement.id"), "pick")
        p.locator("#localFile").set_input_files({"name": "take.wav", "mimeType": "audio/wav", "buffer": data})
        p.wait_for_function('!importer.open || $("fileError").textContent')
        self.assertFalse(p.locator("#fileError").text_content())
        self.assertEqual(p.evaluate("notes.map(n=>[n.t,n.midi,n.string,n.end])"),
                         [[n.time, n.midi, n.string, n.end] for n in expected])
        self.assertFalse(p.locator("#parts").is_visible())
        self.assertFalse(p.locator("#compare").is_visible())
        with p.expect_download() as saved:
            p.keyboard.press("Control+s")
        copy = self.path.with_name("copy.html")
        saved.value.save_as(copy)
        self.assertNotIn("Initial take", copy.read_text())
        self.assertNotIn("Rhythm take", copy.read_text())
        p.goto(copy.as_uri())
        p.wait_for_function("audio.readyState>=2")
        self.assertEqual(p.evaluate("song.title"), "take")
        self.assertTrue(p.locator("#open").is_visible())
        with p.expect_download() as pitch:
            p.keyboard.press("c")
        with pitch.value.path().open() as output:
            rows = list(csv.DictReader(output))
        self.assertEqual(int(rows[0]["string"]), expected[0].string)
        self.assertAlmostEqual(float(rows[len(rows) // 2]["hz"]), 440, delta=1)

    def test_failed_import_and_escape_keep_current_song(self):
        p = self.page
        p.locator("#open").click()
        p.locator("#localFile").set_input_files({"name": "bad.wav", "mimeType": "audio/wav", "buffer": b"bad"})
        p.wait_for_function('$("fileError").textContent.length>0')
        p.keyboard.press("Escape")
        self.assertEqual(p.evaluate("document.activeElement.id"), "open")
        self.assertEqual(p.evaluate("song.title"), "Initial take")
        p.keyboard.press("e")
        p.keyboard.press("3")
        p.keyboard.press("Escape")
        p.keyboard.press("o")
        p.locator("#localFile").set_input_files({"name": "next.wav", "mimeType": "audio/wav",
                                                "buffer": wav_bytes(tone())})
        self.assertTrue(p.locator("#unsaved").is_visible())
        p.keyboard.press("Escape")
        self.assertEqual(p.evaluate("notes[0].string"), 3)
        self.assertTrue(p.evaluate("worker===null"))

    def test_calibration_survives_a_saved_copy_without_embedding_the_six_notes(self):
        p = self.page

        def choose(data):
            p.locator("#localFile").set_input_files({"name": "guitar.wav", "mimeType": "audio/wav",
                                                     "buffer": data})
            p.wait_for_function('!importer.open || $("fileError").textContent')

        p.keyboard.press("i")
        self.assertEqual(p.evaluate("document.activeElement.id"), "pick")
        choose(wav_bytes(tone()))
        self.assertIn("string", p.locator("#fileError").text_content())
        self.assertEqual(p.evaluate("song.title"), "Initial take")
        data = wav_bytes(six_strings())
        profile = calibrate(*read_audio(io.BytesIO(data)))
        choose(data)
        self.assertFalse(p.locator("#fileError").text_content())
        self.assertEqual(p.evaluate("song.title"), "Initial take")
        np.testing.assert_allclose(p.evaluate("studioModel.profile"), profile.stretch, rtol=1e-4)
        with p.expect_download() as saved:
            p.keyboard.press("Control+s")
        copy = self.path.with_name("instrument.html")
        saved.value.save_as(copy)
        self.assertNotIn(base64.b64encode(data).decode()[6000:8000], copy.read_text())
        p.goto(copy.as_uri())
        np.testing.assert_allclose(p.evaluate("studioModel.profile"), profile.stretch, rtol=1e-4)
        p.keyboard.press("o")
        take = wav_bytes(np.r_[np.zeros(1600), pluck(64, STRETCH[1]), np.zeros(1600)])
        expected = transcribe(*read_audio(io.BytesIO(take)), self.model, profile=profile)
        self.assertTrue(expected)
        choose(take)
        self.assertFalse(p.locator("#fileError").text_content())
        self.assertEqual(p.evaluate("notes.map(n=>[n.t,n.midi,n.string,n.end])"),
                         [[n.time, n.midi, n.string, n.end] for n in expected])
        self.assertIn("Calibrated", p.locator("#detail").text_content())
        p.keyboard.press("i")
        p.locator("#clearGuitar").click()
        self.assertIsNone(p.evaluate("studioModel.profile"))
        self.assertEqual(p.evaluate("song.title"), "guitar")


if __name__ == "__main__":
    unittest.main()
