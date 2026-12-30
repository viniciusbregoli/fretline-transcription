"""Interaction tests with optional Playwright and its headless Chromium."""

import csv
from pathlib import Path
import tempfile
import unittest
from importlib.util import find_spec

import numpy as np

from fretline.audio import read_audio
from fretline.fingering import Note
from fretline.lead import LeadNote
from fretline.midi import performance
from fretline.pitch import track_pitch
from fretline.player import document, recording_data, render
from fretline.polyphony import TimedNote
from fretline.samples import ATTACK, NOTES, PERIOD, load_bank
from test_fretline import RATE, pluck, tone


@unittest.skipUnless(find_spec("playwright"), "Requires Playwright")
class PlayerBrowserTests(unittest.TestCase):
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

    def open_motion(self):
        audio = tone()
        notes = [TimedNote(.1, 57, 4, .51), TimedNote(.6, 64, 2, .81)]
        data = recording_data(audio, RATE, notes, "Motion")
        data["notes"][0].update(curve=[57] * 11 + [58] * 10 + [59] * 20, bend=200, vibrato=0)
        data["notes"][1].update(curve=[64] * 21, bend=0, vibrato=0)
        path = self.root / "shape.html"
        path.write_text(document(data))
        self.page.goto(path.as_uri())
        self.page.wait_for_function("audio.readyState>=2")

    def test_preview_and_transfer_keep_the_destination_note_and_export_its_new_pitch(self):
        self.open_motion()
        p = self.page
        before = p.evaluate("notes")
        p.keyboard.press("x")
        self.assertEqual(p.evaluate("document.activeElement.id"), "shapeBefore")
        for key in ["h", "c", "k", "v", "l", "2"]:
            p.keyboard.press(key)
        p.wait_for_function("!shaping.media.paused && shaping.media.loop")
        self.assertEqual(p.evaluate("notes"), before)
        self.assertEqual(p.evaluate("shaping.draft.curve"), [64] * 6 + [64.5] * 5 + [65] * 10)
        p.keyboard.press("Control+k")
        p.locator("#search").fill("apply pitch")
        p.keyboard.press("Enter")
        p.wait_for_function("!shape.open")
        self.assertEqual(p.evaluate("document.activeElement.id"), "shapeOpen")
        after = p.evaluate("notes")
        self.assertEqual(after[0], before[0])
        self.assertEqual(after[1]["bend"], 100)
        for key in ["t", "end", "midi", "string", "fret"]:
            self.assertEqual(after[1][key], before[1][key])
        self.assertEqual(after[1]["measured"]["curve"], before[1]["curve"])
        self.assertEqual(self.download("m", "edit.mid").read_bytes(), performance(dict(notes=after, hop=.01)))
        with self.download("t", "edit.csv").open() as tab:
            self.assertEqual([n["possible_bend_cents"] for n in csv.DictReader(tab)], ["200", "100"])
        with self.download("c", "pitch.csv").open() as pitch:
            rows = list(csv.DictReader(pitch))
            self.assertEqual(float(rows[-1]["cents_from_midi"]), 100)
        saved = self.download("Control+s", "edit.html")
        p.goto(saved.as_uri())
        self.assertTrue(p.evaluate("!hasEdits() && !copiedPitch"))
        self.assertEqual(p.evaluate("notes"), after)
        for key in ["x", "k", "m", "Enter"]:
            p.keyboard.press(key)
        self.assertEqual(p.evaluate("notes"), before)

    def test_pitch_and_position_share_history_and_cancelling_discards_the_preview(self):
        self.open_motion()
        p = self.page
        p.set_viewport_size({"width": 350, "height": 640})
        for key in ["x", "0"]:
            p.keyboard.press(key)
        self.assertTrue(p.evaluate("shape.scrollWidth<=shape.clientWidth"))
        self.assertEqual(p.evaluate("shaping.draft.curve"), [57] * 41)
        p.keyboard.press("Escape")
        self.assertTrue(p.evaluate("!shape.open && !hasEdits()"))
        for key in ["x", "h", "Enter", "e", "3", "Escape", "Control+z"]:
            p.keyboard.press(key)
        self.assertEqual(p.evaluate("[notes[0].string,notes[0].bend]"), [4, 100])
        p.keyboard.press("Control+z")
        self.assertTrue(p.evaluate("!hasEdits() && !notes[0].measured"))
        for _ in range(2):
            p.keyboard.press("Control+Shift+z")
        self.assertEqual(p.evaluate("[notes[0].string,notes[0].bend]"), [3, 100])
        p.keyboard.press("x")
        p.locator("#shapeAmount").focus()
        p.keyboard.press("ArrowRight")
        self.assertEqual(p.evaluate("shaping.draft.bend"), 101)

    def test_slide_on_the_neck_can_be_resized_flattened_and_restored(self):
        p = self.page
        p.set_viewport_size({"width": 350, "height": 640})
        note = LeadNote(.1, 62, 4, .81, (62,) * 16 + tuple(range(61, 55, -1)) + (55,) * 49, 0, 0, 0, -7)
        path = self.root / "slide.html"
        path.write_text(render(tone(), RATE, [note], "Slide"))
        p.goto(path.as_uri())
        p.wait_for_function("audio.readyState>=2")
        p.evaluate("selectNote(0)")
        self.assertEqual(p.evaluate("[soundingFret(0,.2),soundingFret(0,.3),soundingFret(0,.6)]"), [12, 7, 5])
        self.assertLess(p.evaluate("lowCents"), -700)
        p.keyboard.press("e")
        self.assertTrue(p.locator('#strings [data-string="3"]').is_disabled())
        self.assertTrue(p.locator('#strings [data-string="2"]').is_disabled())
        for key in ["Escape", "x", "-", "Enter"]:
            p.keyboard.press(key)
        self.assertEqual(p.evaluate("[notes[0].slide,notes[0].curve.at(-1)]"), [-6, 56])
        with self.download("t", "slide.csv").open() as tab:
            self.assertEqual(next(csv.DictReader(tab))["possible_slide_to_fret"], "6")
        self.assertEqual(self.download("m", "slide.mid").read_bytes(), performance(dict(notes=p.evaluate("notes"), hop=.01)))
        for key in ["x", "0", "Enter"]:
            p.keyboard.press(key)
        self.assertNotIn("slide", p.evaluate("notes[0]"))
        self.assertEqual(p.evaluate("notes[0].measured.slide"), -7)
        p.keyboard.press("Control+z")
        self.assertEqual(p.evaluate("notes[0].slide"), -6)
        p.goto(self.download("Control+s", "copy.html").as_uri())
        p.wait_for_function("audio.readyState>=2")
        for key in ["x", "m", "Enter"]:
            p.keyboard.press(key)
        self.assertEqual(p.evaluate("[notes[0].slide,soundingFret(0,.6)]"), [-7, 5])

    def test_prebend_edit_starts_raised_in_the_synth_and_writes_the_same_midi(self):
        p = self.page
        note = LeadNote(.1, 64, 2, .91, (66,) * 35 + (64,) * 46, 0, 0, 0, prebend=200)
        path = self.root / "prebend.html"
        samples = .4 * np.sin(2 * np.pi * 330 * np.arange(RATE) / RATE)
        path.write_text(render(samples, RATE, [note], "Pre-bend"))
        p.goto(path.as_uri())
        p.wait_for_function("audio.readyState>=2")
        p.evaluate("selectNote(0)")
        self.assertIn("Pre-bend", p.locator("#markers").text_content())
        p.keyboard.press("e")
        self.assertTrue(p.locator('#strings [data-string="1"]').is_disabled())
        for key in ("Escape", "x", "h", "Enter"):
            p.keyboard.press(key)
        self.assertEqual(p.evaluate("[notes[0].prebend,notes[0].curve[0],notes[0].curve.at(-1)]"), [100, 65, 64])
        with self.download("t", "release.csv").open() as tab:
            self.assertEqual(next(csv.DictReader(tab))["possible_prebend_cents"], "100")
        self.assertEqual(self.download("m", "release.mid").read_bytes(),
                         performance(dict(notes=p.evaluate("notes"), hop=.01)))
        first, last = p.evaluate("""()=>{
          const {samples,rate}=synthesize(true,0);
          return [.03,.45].map(t=>{
            const audio=samples.slice(t*rate,(t+.25)*rate);
            let count=0;
            for(let i=1;i<audio.length;i++)if(audio[i-1]<0&&audio[i]>=0)count++;
            return count*4;
          });
        }""")
        self.assertAlmostEqual(first, 349, delta=4)
        self.assertAlmostEqual(last, 330, delta=4)
        for key in ("x", "0", "Enter"):
            p.keyboard.press(key)
        self.assertNotIn("prebend", p.evaluate("notes[0]"))
        p.keyboard.press("Control+z")
        self.assertEqual(p.evaluate("notes[0].prebend"), 100)

    def test_pitch_interpolation_preserves_gaps_and_retimes_vibrato(self):
        self.open_motion()
        result = self.page.evaluate("""()=>{
          const src={midi:60,curve:[60,60.5,null,60,61],bend:100,depth:14,vibrato:6};
          const target={midi:62,curve:Array(9).fill(62)};
          return [fitPitch(src,target,2),fitPitch(src,target,5).limited];
        }""")
        self.assertEqual(result[0]["curve"], [62, 62.5, 63, None, None, None, 62, 63, 64])
        self.assertEqual([result[0][k] for k in ["depth", "vibrato", "bend"]], [28, 3, 200])
        self.assertTrue(result[1])

    def test_layer_preserves_the_bend_and_repeats_the_original_vibrato_rate(self):
        self.open_motion()
        p = self.page
        p.evaluate("""()=>{
          const bend=Array.from({length:81},(_,i)=>57+2*Math.min(1,i/20));
          const curve=Array.from({length:161},(_,i)=>64+i*.002+.25*Math.sin(2*Math.PI*i/16));
          Object.assign(notes[0],{curve:bend,bend:200,end:.91});
          Object.assign(notes[1],{curve,t:.95,end:2.56,vibrato:6.25,depth:25});
        }""")
        for key in ["x", "k", "c", "j", "v"]:
            p.keyboard.press(key)
        self.assertEqual(p.evaluate("shaping.draft.vibrato"), 12.5)
        p.keyboard.press("a")
        self.assertEqual(p.evaluate("[shaping.draft.bend,shaping.draft.vibrato,shaping.draft.depth]"),
                         [200, 6.25, 25])
        residual = np.asarray(p.evaluate("shaping.draft.curve.map((v,i)=>v-notes[0].curve[i])"))
        self.assertAlmostEqual(residual[0], 0)
        self.assertAlmostEqual(residual[-1], 0)
        self.assertAlmostEqual(np.ptp(residual), .5, delta=.01)
        np.testing.assert_allclose(residual[10:59], residual[26:75], atol=.002)
        p.keyboard.press("0")
        self.assertTrue(p.locator("#shapeApply").is_disabled())
        self.assertTrue(p.evaluate("!vibratoCycle({vibrato:5,curve:Array(100).fill(null)})"))
        for key in ["+", "Enter"]:
            p.keyboard.press(key)
        with self.download("t", "layer.csv").open() as exported:
            row = next(csv.DictReader(exported))
            self.assertEqual(row["possible_vibrato_depth_cents"], "5")
            self.assertEqual(row["possible_vibrato_hz"], "6.25")
            self.assertEqual(row["possible_bend_cents"], "200")

    def test_editor_blocks_an_edit_above_midi_range(self):
        self.open_motion()
        p = self.page
        p.evaluate("notes[0].curve[18]=59.4")
        p.keyboard.press("x")
        p.locator("#shapeAmount").focus()
        p.keyboard.press("End")
        self.assertTrue(p.locator("#shapeApply").is_disabled())
        self.assertTrue(p.locator("#shapeCopy").is_disabled())
        self.assertIn("400", p.locator("#shapeHint").inner_text())
        p.keyboard.press("h")
        self.assertFalse(p.locator("#shapeApply").is_disabled())

    def test_retuning_changes_only_voiced_audio_and_keeps_the_original_pitch_for_playback(self):
        p = self.page
        self.assertTrue(p.locator("#takeSound").is_hidden())
        offset = np.clip((np.arange(RATE) / RATE - .1) * 8, 0, 2)
        audio = np.r_[pluck(offset), pluck(np.zeros(RATE))]
        curve = list(69 + offset[::160])
        curve[63:69] = [None] * 6
        data = recording_data(audio, RATE, [
            LeadNote(.1, 69, 1, 1.1, tuple(curve), 200, 0, 0),
            LeadNote(1.3, 69, 1, 2.3, (69,) * 100, 0, 0, 0),
        ], "Retune")
        path = self.root / "lead.html"
        path.write_text(document(data))
        p.goto(path.as_uri())
        p.wait_for_function("audio.readyState>=2")
        p.keyboard.press("z")
        p.wait_for_function('takeSound && mode==="tab" && audio.readyState>=2')
        self.assertEqual(p.evaluate("displayedPitch(0,55)"), 69)
        self.assertEqual(p.locator("#tab").text_content(), "Straight take")

        def render(name):
            samples, rate = read_audio(str(self.download("w", name)))
            self.assertEqual(rate, RATE)
            return samples

        def center(samples):
            frames = track_pitch(samples, RATE)
            hz = np.median([frame.hz for frame in frames if .51 < frame.time < .67])
            return 12 * np.log2(hz / 440)

        straight = render("straight.wav")
        self.assertAlmostEqual(center(straight), 0, delta=.03)
        p.keyboard.press("Control+k")
        p.locator("#search").fill("edited recording")
        p.keyboard.press("Enter")
        p.wait_for_function('mode==="curve"')
        dry = render("dry.wav")
        expected = (audio * 32767).astype("<i2") / 32768
        np.testing.assert_array_equal(dry, expected)
        p.keyboard.press("x")
        self.assertTrue(p.evaluate("shaping.take"))
        for key in ["h", "2"]:
            p.keyboard.press(key)
        p.wait_for_function("!shaping.media.paused")
        p.keyboard.press("Enter")
        half = render("half.wav")
        self.assertAlmostEqual(center(half), 1, delta=.03)
        self.assertEqual(p.evaluate("displayedPitch(0,55)"), 70)
        times = np.arange(len(dry)) / RATE
        untouched = (times < .112) | (times >= 1.095) | ((times >= .73) & (times < .79))
        np.testing.assert_array_equal(half[untouched], dry[untouched])
        p.keyboard.press("1")
        self.assertEqual(p.evaluate("displayedPitch(0,55)"), 71)
        self.assertTrue(p.evaluate("song.audio===audio.src"))
        p.keyboard.press("Control+z")
        np.testing.assert_array_equal(render("undo.wav"), dry)
        p.keyboard.press("Control+Shift+z")
        p.goto(self.download("Control+s", "saved.html").as_uri())
        p.keyboard.press("z")
        p.wait_for_function('takeSound && mode==="curve"')
        np.testing.assert_array_equal(render("reopened.wav"), half)

    def test_note_preview_moves_a_pick_past_another_and_reassigns_reference_matches(self):
        self.notes = [TimedNote(.1, 57, 4, .4), TimedNote(.5, 69, 2, .8)]
        self.reference = [Note(.1, 57, 4), Note(.5, 69, 1), Note(.7, 58, 3)]
        self.open_example()
        p = self.page
        initial = p.evaluate("notes")
        p.keyboard.press(".")
        self.assertEqual(p.evaluate("document.activeElement.id"), "noteAdd")
        p.keyboard.press("ArrowUp")
        p.locator("#noteTime").fill("0.69")
        p.keyboard.press("Tab")
        p.keyboard.press("ArrowRight")
        p.keyboard.press("p")
        p.wait_for_function("!correcting.media.paused")
        self.assertEqual(p.evaluate("notes"), initial)
        self.assertEqual(p.evaluate("correcting.draft.midi"), 58)
        p.keyboard.press("Escape")
        self.assertEqual(p.evaluate("document.activeElement.id"), "noteOpen")
        self.assertFalse(p.evaluate("hasEdits()"))
        for key in [".", "ArrowUp", *(["Shift+ArrowRight"] * 6), "Control+k"]:
            p.keyboard.press(key)
        p.locator("#search").fill("apply this change")
        p.keyboard.press("Enter")
        self.assertEqual(p.evaluate("notes.map(n=>[n.t,n.midi])"), [[.5, 69], [.7, 58]])
        self.assertEqual(p.evaluate("song.reference.map(n=>n?.string)"), [1, 3])
        self.assertEqual(p.evaluate("current(audio.currentTime)"), 1)
        self.assertEqual(p.locator("#changes").text_content(), "1 edit")
        p.keyboard.press("Control+z")
        self.assertEqual(p.evaluate("notes"), initial)
        self.assertFalse(p.evaluate("hasEdits()"))
        self.assertEqual(p.evaluate("song.reference.map(n=>n?.string)"), [4, 1])
        p.keyboard.press("Control+Shift+z")
        p.keyboard.press("e")
        p.keyboard.press("3")
        self.assertTrue(p.evaluate("$('jump').disabled===false && notes[1].string===3"))
        for key in ["Control+z", "Control+z"]:
            p.keyboard.press(key)
        self.assertEqual(p.evaluate("notes"), initial)

    def test_add_and_delete_protect_the_string_and_survive_save_and_export(self):
        self.open_motion()
        p = self.page
        p.set_viewport_size(dict(width=320, height=620))
        initial = p.evaluate("notes")
        for key in ["k", "+", "4"]:
            p.keyboard.press(key)
        self.assertTrue(p.evaluate("notePanel.scrollWidth<=notePanel.clientWidth"))
        self.assertIn("in use", p.locator("#noteHint").text_content())
        self.assertTrue(p.locator("#noteApply").is_disabled())
        p.keyboard.press("g")
        self.assertAlmostEqual(p.evaluate("correcting.draft.t"), .51)
        p.locator("#noteFret").fill("23")
        p.keyboard.press("Enter")
        self.assertTrue(p.locator("#noteApply").is_disabled())
        p.locator("#noteFret").fill("5")
        p.keyboard.press("Enter")
        self.assertEqual(p.evaluate("notes.map(n=>n.midi)"), [57, 55, 64])
        self.assertEqual(p.evaluate("notes[1].curve"), [55] * 25)
        for key in ["j", ".", "Delete", "Escape"]:
            p.keyboard.press(key)
        self.assertEqual(p.evaluate("notes.length"), 3)
        for key in [".", "Delete", "Enter"]:
            p.keyboard.press(key)
        after = p.evaluate("notes")
        self.assertEqual([n["midi"] for n in after], [55, 64])
        self.assertEqual(p.evaluate("last"), 1)
        self.assertEqual(p.locator("#changes").text_content(), "2 edits")
        self.assertEqual(self.download("m", "moved.mid").read_bytes(), performance(dict(notes=after, hop=.01)))
        with self.download("t", "tab.csv").open() as tab:
            self.assertEqual([row["onset_s"] for row in csv.DictReader(tab)], ["0.51", "0.6"])
        with self.download("c", "pitch.csv").open() as pitch:
            self.assertEqual({row["midi"] for row in csv.DictReader(pitch)}, {"55", "64"})
        saved = self.download("Control+s", "rewrite.html")
        for key in ["Control+z", "Control+z"]:
            p.keyboard.press(key)
        self.assertEqual(p.evaluate("notes"), initial)
        self.assertFalse(p.evaluate("hasEdits()"))
        p.goto(saved.as_uri())
        self.assertEqual(p.evaluate("notes"), after)
        self.assertFalse(p.evaluate("hasEdits()"))
        for key in [".", "Delete", "Enter", ".", "Delete"]:
            p.keyboard.press(key)
        self.assertTrue(p.locator("#noteDelete").is_disabled())
        self.assertEqual(p.evaluate("notes.length"), 1)

    def test_timing_and_pitch_edits_replay_the_original_pluck_at_the_new_time(self):
        offset = np.minimum(2, np.arange(RATE) / (RATE / 8))
        source = np.r_[pluck(offset), pluck(np.zeros(RATE))]
        data = recording_data(source, RATE, [
            LeadNote(.1, 69, 1, 1.1, tuple(69 + offset[::160]), 200, 0, 0),
            LeadNote(1.3, 69, 1, 2.3, (69,) * 100, 0, 0, 0),
        ], "Move")
        path = self.root / "move.html"
        path.write_text(document(data))
        p = self.page
        p.goto(path.as_uri())
        p.wait_for_function("audio.readyState>=2")
        for key in ["x", "h", "Enter", ".", "ArrowUp", "Shift+ArrowRight"]:
            p.keyboard.press(key)
        p.locator("#noteLength").fill("0.65")
        p.keyboard.press("Tab")
        p.keyboard.press("z")
        p.wait_for_function("correcting.take")
        p.keyboard.press("p")
        p.wait_for_function("!correcting.media.paused && correcting.media.readyState>=2")
        window = p.evaluate("[correcting.from,correcting.until]")
        preview = p.evaluate("""async () => {
          const data=await (await fetch(correcting.media.src)).arrayBuffer();
          return Array.from(new Int16Array(data,44));
        }""")
        self.assertFalse(p.evaluate("takeSound"))
        p.keyboard.press("Enter")
        p.keyboard.press("z")
        p.wait_for_function("takeSound && mode==='curve' && audio.readyState>=2")
        note = p.evaluate("notes[0]")
        self.assertEqual((note["midi"], note["t"], note["end"]), (70, .2, .85))
        self.assertEqual((note["curve"][-1], note["measured"]["curve"][-1]), (71, 72))
        self.assertEqual(note["played"]["curve"], data["notes"][0]["curve"])
        self.assertEqual(len(note["levels"]), 65)
        original = (source * 32767).astype("<i2") / 32768

        def render(name):
            samples, rate = read_audio(str(self.download("w", name)))
            self.assertEqual(rate, RATE)
            return samples

        def pitch(samples):
            hz = np.median([f.hz for f in track_pitch(samples, RATE) if .47 < f.time < .7])
            return 69 + 12 * np.log2(hz / 440)

        edited = render("move.wav")
        start, stop = [round(t * RATE) for t in window]
        np.testing.assert_array_equal(edited[start:stop], np.array(preview) / 32768)
        self.assertAlmostEqual(pitch(edited), 71, delta=.025)
        np.testing.assert_array_equal(edited[round(1.2 * RATE):], original[round(1.2 * RATE):])
        self.assertEqual(np.max(abs(edited[round(.12 * RATE):round(.19 * RATE)])), 0)
        self.assertEqual(np.max(abs(edited[round(.87 * RATE):RATE])), 0)
        p.keyboard.press("2")
        self.assertAlmostEqual(pitch(render("straight.wav")), 70, delta=.025)
        for key in ["3", ".", "Delete", "Enter"]:
            p.keyboard.press(key)
        self.assertEqual(np.max(abs(render("delete.wav")[round(.12 * RATE):RATE])), 0)
        p.keyboard.press("Control+z")
        np.testing.assert_array_equal(render("restore.wav"), edited)
        saved = self.download("Control+s", "move-saved.html")
        for key in ["Control+z", "Control+z"]:
            p.keyboard.press(key)
        np.testing.assert_array_equal(render("undo.wav"), original)
        p.goto(saved.as_uri())
        p.keyboard.press("z")
        p.wait_for_function("takeSound && mode==='curve'")
        np.testing.assert_array_equal(render("reopen.wav"), edited)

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

    def test_lead_replay_matches_the_drop_in_volume_after_a_release(self):
        ratios = self.page.evaluate("""()=>{
          notes=[{t:0,end:1,midi:57,curve:Array(100).fill(57).fill(59,15,49),
            levels:Array(100).fill(1000).fill(250,50)}];
          independent=true;
          return [false,true].map(expressive=>{
            const {samples,rate}=synthesize(expressive,0);
            const rms=noteLevels(samples,rate,0,samples.length,100);
            return rms[68]/rms[30];
          });
        }""")
        for ratio in ratios:
            self.assertAlmostEqual(ratio, 0.25, delta=0.02)

    def test_sampled_tab_changes_sound_on_edits_and_preserves_the_take(self):
        # Two different waveforms for the same A on D and G make stale audio
        # or reversed string order audible to the test.
        bank = np.zeros((NOTES, ATTACK + PERIOD), dtype="<i2")
        phase = np.r_[np.arange(ATTACK) * 220 / 16000, np.arange(PERIOD) / PERIOD] * (2 * np.pi)
        bank[2 * 23 + 7] = 14000 * np.sin(phase)
        bank[3 * 23 + 2] = 12000 * (np.sin(phase) + 0.7 * np.sin(2 * phase))
        samples = self.root / "bank.npz"
        credit = "</script><script>window.injected=1</script>"
        np.savez(samples, waves=bank, credit=credit)
        data = recording_data(tone(), RATE, [TimedNote(0.1, 57, 4, 1.0)], "Test")
        data["notes"][0]["curve"] = [57] * 20 + [59] * 70
        page = self.root / "guitar.html"
        page.write_text(document(data, bank=load_bank(samples)))
        p = self.page
        p.goto(page.as_uri())
        p.wait_for_function("audio.readyState >= 2")
        self.assertFalse(p.evaluate("Boolean(window.injected)"))
        self.assertEqual(p.locator("#credit").text_content(), credit)
        self.assertTrue(p.locator("#tone").is_visible())
        p.keyboard.press("2")
        p.wait_for_function("audio.readyState>=2")
        url = p.evaluate("audio.src")
        wav = self.download("w", "fixed.wav")
        fixed, rate = read_audio(str(wav))
        self.assertIn(b"INFOICMT", wav.read_bytes())
        self.assertIn(credit.encode(), wav.read_bytes())
        self.assertEqual(wav.stat().st_size, 8 + int.from_bytes(wav.read_bytes()[4:8], "little"))
        self.assertEqual(rate, 22050)
        self.assertFalse(fixed[:rate // 10].any())
        self.assertGreater(np.max(abs(fixed)), 0.7)
        p.keyboard.press("e")
        p.keyboard.press("h")
        p.wait_for_function("previewNote&&!previewNote.paused")
        p.keyboard.press("3")
        p.wait_for_function("audio.readyState>=2")
        self.assertTrue(p.evaluate("!previewNote"))
        self.assertNotEqual(p.evaluate("audio.src"), url)
        self.assertAlmostEqual(p.evaluate("audio.currentTime"), 0.1, delta=0.001)
        changed, _ = read_audio(str(self.download("w", "other.wav")))
        self.assertGreater(np.mean(abs(changed - fixed)), 0.05)
        p.keyboard.press("Control+z")
        restored, _ = read_audio(str(self.download("w", "restored.wav")))
        np.testing.assert_array_equal(fixed, restored)
        p.keyboard.press("Escape")
        p.keyboard.press("3")
        bent, _ = read_audio(str(self.download("w", "bent.wav")))
        for wave, expected in [(fixed, 220), (bent, 247)]:
            tail = wave[rate // 2:9 * rate // 10]
            crossings = np.flatnonzero((tail[1:] >= 0) & (tail[:-1] < 0))
            self.assertAlmostEqual(rate / np.diff(crossings).mean(), expected, delta=0.5)
        p.keyboard.press("q")
        self.assertTrue(p.locator("#pluck").is_disabled())
        p.keyboard.press("q")
        saved = self.download("Control+s", "reopen.html")
        p.goto(saved.as_uri())
        p.wait_for_function("audio.readyState>=2")
        self.assertTrue(p.evaluate("useSamples && mode==='original'"))
        self.assertEqual(p.evaluate("song.audio"), data["audio"])
        self.assertEqual(p.evaluate("bank.frets"), 23)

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
