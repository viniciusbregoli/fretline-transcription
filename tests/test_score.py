"""Offline tab sheet, beat grid and export checks."""

from importlib.util import find_spec
from pathlib import Path
import shutil
import tempfile
import unittest
from xml.etree import ElementTree

import numpy as np

from fretline.player import document, recording_data
from fretline.polyphony import TimedNote
from fretline.tempo_benchmark import estimates
from test_fretline import RATE


def example():
    notes = [TimedNote(k / 2, 57 + (k % 4), 4, k / 2 + .45) for k in range(12)]
    notes.extend([TimedNote(.02, 64, 2, .7), TimedNote(1.5, 67, 1, 2.25)])
    samples = np.zeros(RATE * 6)
    data = recording_data(samples, RATE, sorted(notes, key=lambda n: n.time), "Short <study> & chords")
    data["notes"][0].update(curve=[57] * 10 + [58] * 15 + [59] * 20, bend=200)
    data["notes"][1].update(curve=[64] * 68, vibrato=5)
    return data


@unittest.skipUnless(shutil.which("node"), "The tempo benchmark uses Node.js")
class TempoTests(unittest.TestCase):
    def test_pulse_with_a_count_in_and_an_unmeasured_phrase(self):
        notes = [dict(t=.15 + k * .6, midi=55, end=.6 + k * .6) for k in range(20)]
        self.assertEqual(estimates([notes, notes[:5], []]), [100, None, None])


@unittest.skipUnless(find_spec("playwright"), "Requires Playwright")
class ScoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from playwright.sync_api import sync_playwright

        driver = sync_playwright().start()
        cls.addClassCleanup(driver.stop)
        cls.browser = driver.chromium.launch(headless=True, args=["--mute-audio", "--disable-audio-output"])
        cls.addClassCleanup(cls.browser.close)

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.page = self.browser.new_page(offline=True)
        self.addCleanup(self.page.close)
        self.errors = []
        self.page.on("pageerror", lambda error: self.errors.append(str(error)))
        self.page.set_default_timeout(5000)
        self.load(example())

    def load(self, data):
        path = self.root / "sheet.html"
        path.write_text(document(data))
        self.page.goto(path.as_uri())
        self.page.wait_for_function("audio.readyState>=2")
        self.press(",")

    def tearDown(self):
        self.assertEqual(self.errors, [])

    def press(self, *keys):
        for key in keys:
            self.page.keyboard.press(key)

    def download(self, key, name):
        with self.page.expect_download() as event:
            self.press(key)
        path = self.root / name
        event.value.save_as(path)
        return path

    def test_meter_chord_spacing_tied_note_and_text_tab(self):
        p = self.page
        self.assertEqual(p.evaluate("document.activeElement.id"), "sheetPlay")
        self.assertEqual(p.evaluate("[reading.score.bpm,reading.score.bars.length]"), [120, 3])
        self.assertEqual(p.evaluate("reading.score.events.slice(0,2).map(e=>e.tick)"), [0, 0])
        self.assertEqual(p.evaluate("reading.score.bars[1].held.map(e=>e.n.midi)"), [67])
        self.assertEqual(p.locator("#sheet .fret").count(), 14)
        self.assertEqual(p.locator("#sheet .carry").count(), 1)
        self.assertEqual(p.locator("#sheet .motionLine").count(), 2)
        tab = self.download("t", "test.txt").read_text()
        self.assertIn("120 BPM   4/4", tab)
        self.assertIn("D|7b9", tab)
        self.assertIn("B|5~", tab)
        self.assertIn("e|=", tab)
        self.assertEqual(tab.count("Bar "), 3)
        self.press("Escape")
        self.assertEqual(p.evaluate("document.activeElement.id"), "sheetOpen")

    def test_prebend_and_release_keep_the_fret_and_one_attack(self):
        data = example()
        data["notes"][0].update(curve=[59] * 23 + [57] * 22, bend=0, prebend=200)
        self.load(data)
        self.assertEqual(self.page.locator("#sheet .fret").count(), 14)
        self.assertIn("D|7pb9r7", self.download("t", "prebend.txt").read_text())
        xml = ElementTree.parse(self.download("x", "prebend.musicxml"))
        technical = xml.find(".//technical[bend]")
        self.assertEqual(technical.findtext("fret"), "7")
        self.assertEqual([b.text for b in technical.findall("./bend/bend-alter")], ["-2", "-2"])
        self.assertIsNotNone(technical.find("./bend/pre-bend"))
        self.assertIsNotNone(technical.find("./bend/release"))

    def test_slide_destinations_do_not_add_picks(self):
        data = example()
        data["notes"][0].update(curve=[57] * 15 + [62] * 30, bend=0, slide=5)
        data["notes"][1].update(curve=[64] * 12 + [61] * 56, vibrato=0, slide=-3)
        self.load(data)
        self.assertEqual(self.page.locator("#sheet .fret").count(), 14)
        self.assertEqual(self.page.locator("#sheet .motionLine").count(), 2)
        tab = self.download("t", "slide.txt").read_text()
        self.assertIn("D|7/12", tab)
        self.assertIn(r"B|5\2", tab)
        xml = ElementTree.parse(self.download("x", "slide.musicxml"))
        directions = [e.text for e in xml.findall(".//technical/other-technical")]
        self.assertCountEqual(directions, ["Slide to fret 12", "Slide to fret 2"])

    def test_fast_repeated_picks_and_pickup_keep_their_order(self):
        p = self.page
        result = p.evaluate("""() => {
          const list=[.1,.14,.18,.22,.49].map(t=>({t,end:t+.04,midi:57,string:4,fret:7}));
          const score=scoreBars(list,1,{anchor:.49,bpm:90,beats:3});
          return [score.steps,score.bars.map(b=>b.number),
            score.events.map(e=>[e.tick,e.stop]),estimatePulse(list).free];
        }""")
        steps, numbers, events, free = result
        self.assertGreater(steps, 4)
        self.assertTrue(free)
        self.assertEqual(numbers, [0, 1])
        self.assertEqual(len(events), 5)
        for i, (start, stop) in enumerate(events):
            self.assertGreater(stop, start)
            if i:
                self.assertGreaterEqual(start, events[i - 1][1])

    def test_loop_range_click_and_edit_on_the_sheet(self):
        p = self.page
        self.press("]", "b", "l", "Shift+]")
        p.wait_for_function("!audio.paused && reading.click && reading.lastBeat!=null")
        self.assertEqual(p.evaluate("[a,b,looping]"), [2, 6, True])
        self.assertEqual(p.locator("#sheet .is-loop").count(), 2)
        self.press("Space", "b", "l")
        self.assertFalse(p.evaluate("reading.clicks.size || looping"))
        p.locator('#sheetBars [data-pick="1"] text').first.click()
        self.assertEqual(p.evaluate("current(audio.currentTime)"), 1)
        self.press(".", "ArrowUp", "Enter")
        self.assertEqual(p.evaluate("notes[1].fret"), 6)
        self.assertEqual(p.locator('#sheetBars [data-pick="1"] text').first.text_content(), "6")
        self.press("Control+z")
        self.assertEqual(p.evaluate("notes[1].fret"), 5)
        self.press("Control+Shift+z")
        self.assertEqual(p.evaluate("notes[1].fret"), 6)

    def test_manual_grid_stays_with_both_parts_and_reopens_without_moving_notes(self):
        p = self.page
        song = example()
        song.update(part="Solo", partner={**example(), "part": "Rhythm"})
        self.load(song)
        self.press("g")
        p.locator("#sheetBpm").fill("82.5")
        self.press("m")
        self.assertEqual(p.evaluate("reading.score.beats"), 4)
        self.press("Enter", "m", "d")
        self.assertEqual(p.evaluate("[reading.score.bpm,reading.score.beats]"), [165, 5])
        self.assertTrue(p.evaluate("hasEdits()"))
        self.press("k", "k", "a", "r")
        self.assertEqual(p.evaluate("[song.part,song.grid.anchor,reading.score.bpm]"), ["Rhythm", .5, 165])
        self.assertEqual(p.evaluate("song.partner.notes"), song["notes"])
        saved = self.download("Control+s", "grid.html")
        self.press("0")
        self.assertFalse(p.evaluate("hasEdits()"))
        p.goto(saved.as_uri())
        p.wait_for_function("audio.readyState>=2")
        self.press(",")
        self.assertEqual(p.evaluate("[reading.score.bpm,reading.score.beats]"), [165, 5])
        self.assertFalse(p.evaluate("hasEdits()"))
        self.press("0")
        self.assertTrue(p.evaluate("hasEdits()"))
        self.assertEqual(p.evaluate("reading.score.bpm"), 120)

    def test_musicxml_reconstructs_each_pick_and_release_in_the_displayed_grid(self):
        data = example()
        data["notes"][0]["curve"][-10:] = [57] * 10
        data.update(source="Guitar & room <live>", credit="Part A")
        self.load(data)
        xml = ElementTree.parse(self.download("x", "line.musicxml"))
        self.assertEqual(xml.findtext("work/work-title"), data["title"])
        self.assertEqual(xml.findtext("identification/source"), "Guitar & room <live> · Part A")
        self.assertEqual(xml.find("part/measure/direction/sound").get("tempo"), "120")
        self.assertEqual(xml.findtext("part/measure/attributes/clef/sign"), "TAB")
        tuning = [(n.findtext("tuning-step"), n.findtext("tuning-octave"))
                  for n in xml.findall(".//staff-tuning")]
        self.assertEqual(tuning, list(zip("EADGBE", "223334")))
        self.assertEqual([n.text for n in xml.findall(".//bend-alter")], ["2", "-2"])
        self.assertIsNotNone(xml.find(".//bend/release"))
        self.assertEqual(xml.findtext(".//other-technical"), "Vibrato 5 Hz")
        position = 0
        attacks, active = [], {}
        for bar in xml.findall("part/measure"):
            begin = position
            for node in bar.findall("note"):
                duration = int(node.findtext("duration"))
                if node.find("chord") is None:
                    tick = position
                    position += duration
                if node.find("rest") is not None:
                    continue
                string = int(node.findtext("notations/technical/string"))
                fret = int(node.findtext("notations/technical/fret"))
                tied = [tie.get("type") for tie in node.findall("tie")]
                self.assertEqual(tied, [tie.get("type") for tie in node.findall("notations/tied")])
                if "stop" in tied:
                    self.assertEqual(active[string][1:], [tick, string, fret])
                    active[string][1] += duration
                else:
                    active[string] = [tick, tick + duration, string, fret]
                    attacks.append(active[string])
            self.assertEqual(position - begin, 16)
        expected = self.page.evaluate("reading.score.events.map(e=>[e.tick,e.stop,e.n.string,e.n.fret])")
        self.assertEqual(sorted(attacks), sorted(expected))

    def test_musicxml_uses_one_pickup_length_and_orders_the_solo_first(self):
        data = example()
        second = example()
        second["notes"] = [n for n in second["notes"] if n["t"] >= 1]
        data.update(part="Rhythm", partner={**second, "part": "Solo"},
                    grid={"anchor": .5, "beats": 4, "bpm": 120})
        self.load(data)
        xml = ElementTree.parse(self.download("Shift+x", "guitars.musicxml"))
        self.assertEqual([part.text for part in xml.findall(".//part-name")], ["Solo", "Rhythm"])
        for part in xml.findall("part"):
            first = part.find("measure")
            self.assertEqual(first.attrib, dict(number="0", implicit="yes"))
            durations = [sum(int(n.findtext("duration")) for n in bar.findall("note")
                             if n.find("chord") is None) for bar in part.findall("measure")]
            self.assertEqual(durations, [4, 16, 16, 16])
        single = ElementTree.parse(self.download("x", "solo-file.musicxml"))
        self.assertEqual([part.text for part in single.findall(".//part-name")], ["Rhythm"])
        self.assertIsNotNone(xml.find("part/measure/note/rest"))

    def test_print_uses_all_bars_and_leaves_the_player_open(self):
        p = self.page
        p.set_viewport_size(dict(width=320, height=640))
        p.wait_for_function("document.querySelectorAll('.staffLine').length===3")
        self.assertTrue(p.evaluate("""sheet.scrollWidth<=sheet.clientWidth &&
          $("sheetPaper").scrollWidth<=$("sheetPaper").clientWidth"""))
        self.press("Control+k")
        p.locator("#search").fill("print")
        self.assertEqual(p.locator("#actions button").count(), 1)
        self.press("Escape")
        p.evaluate("preparePaper()")
        self.assertEqual(p.locator("#sheetPrintout h1").text_content(), "Short <study> & chords")
        self.assertEqual(p.locator("#sheetPrintout .fret").count(), 14)
        p.evaluate("finishPaper()")
        self.assertTrue(p.pdf(format="A4").startswith(b"%PDF"))
        self.assertTrue(p.evaluate('sheet.open && !$("sheetPrintout")'))
