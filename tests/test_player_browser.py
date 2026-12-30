"""Interaction tests with optional Playwright and its headless Chromium."""

import csv
from pathlib import Path
import tempfile
import unittest
from importlib.util import find_spec

from fretline.fingering import Note
from fretline.player import render
from fretline.polyphony import TimedNote
from test_fretline import RATE, tone


@unittest.skipUnless(find_spec("playwright"), "Requires Playwright")
class PlayerBrowserTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from playwright.sync_api import sync_playwright

        driver = sync_playwright().start()
        cls.addClassCleanup(driver.stop)
        cls.browser = driver.chromium.launch(headless=True, args=["--mute-audio"])
        cls.addClassCleanup(cls.browser.close)

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.page = self.browser.new_page()
        self.addCleanup(self.page.close)
        self.errors = []
        self.page.on("pageerror", lambda error: self.errors.append(str(error)))
        self.page.set_default_timeout(5000)
        self.notes = [Note(0.1, 57, 4), Note(0.5, 69, 2)]
        self.reference = [Note(0.1, 57, 3), Note(0.5, 69, 1)]
        self.open_example()

    def open_example(self, name="Example"):
        path = self.root / "test.html"
        path.write_text(render(tone(), RATE, self.notes, name, self.reference))
        self.page.goto(path.as_uri())
        self.page.wait_for_function("audio.readyState >= 2")

    def tearDown(self):
        self.assertEqual(self.errors, [])

    def download(self, key, name):
        with self.page.expect_download() as saving:
            self.page.keyboard.press(key)
        path = self.root / name
        saving.value.save_as(path)
        return path

    def test_edit_undo_and_reference_navigation(self):
        p = self.page
        p.keyboard.press("e")
        self.assertTrue(p.locator("#positions").is_visible())
        self.assertEqual(p.locator("#strings button").count(), 4)
        p.keyboard.press("1")
        self.assertIn("out of range", p.locator("#status").inner_text())
        self.assertEqual(p.evaluate("notes[0].string"), 4)
        p.keyboard.press("3")
        self.assertEqual(p.evaluate("[notes[0].midi,notes[0].string,notes[0].fret]"), [57, 3, 2])
        self.assertEqual(p.evaluate("mode"), "original")
        p.keyboard.press("d")
        self.assertAlmostEqual(p.evaluate("audio.currentTime"), 0.5, delta=0.002)
        p.get_by_role("button", name="String 1, fret 5").click()
        self.assertTrue(p.locator("#jump").is_disabled())
        p.keyboard.press("Control+z")
        self.assertFalse(p.locator("#jump").is_disabled())
        p.keyboard.press("Control+Shift+z")
        self.assertTrue(p.locator("#jump").is_disabled())
        p.keyboard.press("Escape")
        self.assertFalse(p.locator("#positions").is_visible())
        self.assertEqual(p.evaluate("document.activeElement.id"), "edit")

    def test_single_note_playback_keeps_the_late_bend_audible(self):
        result = self.page.evaluate("""()=>{
          notes=[{t:0,end:5,midi:45,curve:Array(500).fill(45)},
            {t:1,end:5,midi:57,curve:Array(400).fill(57).fill(59,200)}];
          independent=true;
          return [false,true].map(expressive=>{
            const {samples,rate}=synthesize(expressive,1);
            const tail=samples.slice(rate*3,rate*3.5);
            let rises=0;
            for(let i=1;i<tail.length;i++)if(tail[i-1]<0&&tail[i]>=0)rises++;
            return [samples.length/rate,Math.max(...tail),rises*2];
          });
        }""")
        for duration, peak, _ in result:
            self.assertEqual(duration, 4)
            self.assertGreater(peak, 0.05)
        self.assertAlmostEqual(result[0][2], 220, delta=2)
        self.assertAlmostEqual(result[1][2], 247, delta=2)

    def test_saved_copy_reopens_with_edits_and_csv(self):
        self.open_example("</script><script>window.injected=1</script>")
        p = self.page
        p.keyboard.press("e")
        p.keyboard.press("3")
        path = self.download("Control+s", "saved.html")
        p.goto(path.as_uri())
        p.wait_for_function("audio.readyState >= 2")
        self.assertFalse(p.evaluate("Boolean(window.injected)"))
        self.assertEqual(p.evaluate("notes[0].string"), 3)
        self.assertTrue(p.locator("#undo").is_disabled())
        self.assertFalse(p.locator("#positions").is_visible())
        with self.download("t", "tab.csv").open() as exported:
            first = next(csv.DictReader(exported))
        self.assertEqual((first["midi"], first["string"], first["fret"]), ("57", "3", "2"))

    def test_chord_selection_swap_and_export(self):
        self.notes = [TimedNote(0.1, 60, 3, 0.5), TimedNote(0.1, 64, 2, 0.7)]
        self.reference = [Note(0.1, 60, 2), Note(0.1, 64, 3)]
        self.open_example("Chord")
        p = self.page
        midi = p.evaluate("song.midi")
        self.assertEqual(midi, p.evaluate("expressiveMidi(song)"))
        p.keyboard.press("e")
        self.assertEqual(p.evaluate("sounding(audio.currentTime)"), [0, 1])
        for key, index in [("k", 1), ("j", 0), ("d", 1)]:
            p.keyboard.press(key)
            self.assertEqual(p.evaluate("current(audio.currentTime)"), index)
        p.keyboard.press("3")
        self.assertEqual(p.evaluate("notes.map(n=>n.string)"), [2, 3])
        self.assertTrue(p.locator("#jump").is_disabled())
        self.assertNotEqual(midi, p.evaluate("song.midi"))
        p.keyboard.press("Control+z")
        self.assertEqual(p.evaluate("song.midi"), midi)
        p.keyboard.press("Control+Shift+z")
        with self.download("t", "chord.csv").open() as exported:
            rows = list(csv.DictReader(exported))
        self.assertEqual([(r["string"], r["end_s"]) for r in rows], [("2", "0.5"), ("3", "0.7")])
        self.assertEqual(p.evaluate("sounding(0.6)"), [1])
        self.assertEqual(p.evaluate("current(0.8)"), -1)

    def test_occupied_string_can_block_an_impossible_swap(self):
        self.notes = [TimedNote(0.1, 40, 6, 0.7), TimedNote(0.1, 50, 5, 0.3)]
        self.open_example("Low E")
        p = self.page
        p.keyboard.press("e")
        p.keyboard.press("k")
        p.keyboard.press("6")
        self.assertIn("occupied", p.locator("#status").inner_text())
        self.assertEqual(p.evaluate("notes.map(n=>n.string)"), [6, 5])
        self.assertTrue(p.locator("#undo").is_disabled())

    def test_shortcuts_preserve_text_input_and_switch_audio(self):
        p = self.page
        p.keyboard.press("Control+k")
        p.keyboard.type("edit string")
        self.assertFalse(p.locator("#positions").is_visible())
        p.keyboard.press("Enter")
        self.assertTrue(p.locator("#positions").is_visible())
        p.keyboard.press("Space")
        p.wait_for_function("audio.currentTime > 0.15")
        self.assertFalse(p.locator("#positions").is_visible())
        for key, name in [("2", "tab"), ("3", "curve"), ("1", "original")]:
            p.keyboard.press(key)
            p.wait_for_function("audio.readyState >= 2 && !audio.paused")
            self.assertEqual(p.evaluate("mode"), name)
        p.keyboard.press("Escape")
        self.assertTrue(p.evaluate("audio.paused"))
