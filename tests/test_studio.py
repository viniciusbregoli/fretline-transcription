import base64
import csv
from importlib.util import find_spec
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import wave

import numpy as np

from fretline.audio import read_audio
from fretline.calibrate import calibrate
from fretline.double_stops import follow
from fretline.electric_study import comparison
from fretline.lead import LeadNote, transcribe as transcribe_lead
from fretline.library import document as collection
from fretline.network import KERNELS, LAYOUTS, PARTIALS, Network, predict
from fretline.player import document, recording_data
from fretline.polyphony import TimedNote, decode, transcribe
from fretline.quick_benchmark import pluck as quick_pluck
from fretline.quick_benchmark import pulse_train, render, tension_note
from fretline.studio import package
from test_bend_strings import STRETCH as BEND_STRETCH, moving_string
from test_calibration import STRETCH, pluck, six_strings
from test_curves import octave_vibrato
from test_double_stops import bent_pair
from test_fretline import RATE, tone, wav_bytes
from test_fretline import pluck as moving_note
from test_neural import activations
from test_slides import fret_run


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
        cls.browser = driver.chromium.launch(headless=True, args=["--mute-audio", "--disable-audio-output"])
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

    def open_library(self, extra=()):
        bends = np.minimum(2, np.arange(RATE) / (RATE / 8))
        vibrato = .25 * np.sin(2 * np.pi * np.arange(RATE) * 5 / RATE)
        samples = np.r_[moving_note(bends), moving_note(vibrato)]
        notes = [LeadNote(.1, 69, 1, 1.1, tuple(69 + bends[::160]), 200, 0, 0),
                 LeadNote(1.3, 69, 1, 2.3, tuple(69 + vibrato[::160]), 0, 5, 25)]
        data = recording_data(samples, RATE, notes, "Bend on A")
        pieces = [("vibrato", data), ("duet", fixture()), *extra]
        acoustic = fundamental_model()
        acoustic[0][1][0] = .125
        path = self.path.with_name("library.html")
        path.write_text(collection(pieces, self.model, acoustic, None))
        self.page.goto(path.as_uri())
        self.page.wait_for_function("audio.readyState>=2")

    def test_bend_and_slide_exercise_hides_answers_and_replays_only_misses(self):
        data = fixture()
        partner = data["partner"]
        del partner["audio"], partner["peaks"]
        for tab in (data, partner):
            tab.update(versions=["Solo", "Rhythm"], referenceName="EG-IPT")
        data["ear"] = [dict(string=2, start=69, end=71,
                            voices=[dict(offset=0, length=RATE // 2, curve=[69] * 50),
                                    dict(audio=data["audio"], curve=[71] * 50)])]
        self.open_library([("strings", data)])
        p = self.page
        press = p.keyboard.press
        for key in ("/", "3", "r"):
            press(key)
        previous = p.evaluate("document.activeElement.id")
        press("0")
        p.wait_for_function("listening?.media.readyState>=2")
        self.assertTrue(p.evaluate("ear.open && audio.paused"))
        self.assertEqual(p.evaluate("document.activeElement.id"), "earReplay")
        self.assertIsNone(p.locator("#earBend").get_attribute("aria-pressed"))
        self.assertFalse(p.locator("#earNext").is_visible())
        press("h")
        self.assertEqual(p.evaluate("listening.media.playbackRate"), .5)
        press("Control+k")
        p.locator("#search").fill("slide")
        self.assertIsNone(p.evaluate("listening.deck[0].choice"))
        press("Escape")
        press("s")
        self.assertEqual(p.evaluate("document.activeElement.id"), "earNext")
        press("b")
        p.wait_for_function("listening.media.readyState>=2 && listening.media.src.startsWith('blob:')")
        self.assertEqual(p.evaluate("listening.deck[0].choice"), 1)
        press("n")
        press("s")
        self.assertEqual(p.locator("#earScore").text_content(), "1 of 2 correct")
        press("m")
        self.assertEqual(p.evaluate("listening.deck.length"), 1)
        self.assertFalse(p.locator("#earMisses").is_visible())
        press("b")
        self.assertEqual(p.locator("#earScore").text_content(), "1 of 1 correct")
        self.assertFalse(p.locator("#earMisses").is_visible())
        press("n")
        self.assertEqual(p.evaluate("listening.deck.length"), 2)
        press("Escape")
        self.assertIsNone(p.evaluate("listening"))
        self.assertEqual(p.evaluate("document.activeElement.id"), previous)
        for key in ("/", "1", "0"):
            press(key)
        self.assertTrue(p.evaluate("shape.open && !ear.open"))


    def test_library_previews_vibrato_and_preserves_edits_per_piece_and_part(self):
        self.open_library()
        p = self.page
        press = p.keyboard.press
        press("0")
        p.wait_for_function("shaping?.take && !shaping.media.paused")
        self.assertEqual(p.evaluate("[shaping.layer,shaping.draft.bend,shaping.draft.vibrato]"), [True, 200, 5])
        press("Escape")
        self.assertFalse(p.evaluate("hasEdits()"))
        press("0")
        press("Enter")
        press("0")
        p.wait_for_function('takeSound && mode==="curve" && !audio.paused')
        press("Space")
        press("s")
        press("/")
        self.assertTrue(p.evaluate('document.activeElement===$("libraryChoices").firstElementChild'))
        press("k")
        press("Enter")
        p.wait_for_function("audio.readyState>=2")
        self.assertEqual(p.evaluate("[song.part,studioModel.layers[0].bias[0]]"), ["Solo", .125])
        for key in ["e", "3", "Escape", "r", "/", "1"]:
            press(key)
        p.wait_for_function("audio.readyState>=2")
        self.assertEqual(p.evaluate("[takeSound,mode,looping,speed,notes[0].vibrato]"), [True, "curve", True, .75, 5])
        press("Control+z")
        self.assertFalse(p.evaluate("hasEdits()"))
        press("/")
        press("Control+k")
        p.locator("#search").fill("Rhythm take")
        press("Enter")
        self.assertEqual(p.evaluate("[song.part,hasEdits(),song.partner.notes[0].string]"), ["Rhythm", True, 3])
        press("r")
        press("Control+z")
        self.assertEqual(p.evaluate("notes[0].string"), 4)
        self.assertFalse(p.evaluate("hasEdits()"))

    def test_inserting_a_pick_preserves_the_study_targets_and_history(self):
        self.open_library()
        p = self.page
        for key in ["+", "g", "Enter", "0"]:
            p.keyboard.press(key)
        p.wait_for_function("shaping?.take && !shaping.media.paused")
        self.assertEqual(p.evaluate("[shaping.index,shaping.draft.bend,shaping.draft.vibrato]"), [1, 200, 5])
        for key in ["Escape", "f"]:
            p.keyboard.press(key)
        self.assertEqual(p.evaluate("practiceState.indices"), [1, 2])
        for key in ["Escape", "/", "2", "r", "+", "Enter", "r"]:
            p.keyboard.press(key)
        self.assertTrue(p.evaluate("hasEdits() && song.partner.notes.length===3"))
        for key in ["/", "1", "Control+z"]:
            p.keyboard.press(key)
        self.assertFalse(p.evaluate("hasEdits()"))
        self.assertEqual(p.evaluate("notes.length"), 2)
        for key in [".", "Delete", "Enter"]:
            p.keyboard.press(key)
        self.assertTrue(p.locator("#lesson").is_hidden())
        p.keyboard.press("Control+z")
        self.assertTrue(p.locator("#lesson").is_visible())
        for key in ["/", "2", "r", "Control+z"]:
            p.keyboard.press(key)
        self.assertEqual(p.evaluate("notes.length"), 2)
        self.assertFalse(p.evaluate("hasEdits()"))

    def test_library_keeps_local_takes_in_memory_and_saves_one_recording(self):
        self.open_library()
        p = self.page
        press = p.keyboard.press
        with p.expect_download() as first:
            press("Control+s")
        self.assertNotIn("Rhythm take", first.value.path().read_text())
        for key in ["x", "k", "c", "Escape", "o"]:
            press(key)
        self.assertFalse(p.locator("#leadMode").is_checked())
        press("a")
        self.assertIn("Acoustic", p.locator("#inputGuitar").inner_text())
        data = wav_bytes(tone(440) * np.exp(-((np.arange(RATE) / RATE - .3) / .08) ** 2))
        p.locator("#localFile").set_input_files({"name": "private.wav", "mimeType": "audio/wav", "buffer": data})
        p.wait_for_function('!importer.open || $("fileError").textContent')
        self.assertEqual(p.evaluate("[song.title,copiedPitch.vibrato]"), ["private", 5])
        for key in ["/", "2"]:
            press(key)
        previous = p.evaluate("document.activeElement.id")
        press("/")
        self.assertEqual(p.locator("#libraryChoices button").count(), 3)
        press("Escape")
        self.assertEqual(p.evaluate("document.activeElement.id"), previous)
        with p.expect_download() as paired:
            press("Control+s")
        contents = paired.value.path().read_text()
        self.assertIn("Rhythm take", contents)
        self.assertNotIn("private", contents)
        self.assertNotIn(base64.b64encode(data).decode()[3800:4900], contents)
        press("/")
        press("3")
        with p.expect_download() as local:
            press("Control+s")
        copy = self.path.with_name("private.html")
        local.value.save_as(copy)
        self.assertNotIn("Bend on A", copy.read_text())
        p.goto(copy.as_uri())
        p.wait_for_function("audio.readyState>=2")
        self.assertEqual(p.evaluate("[song.title,studioModel.layers[0].bias[0],library,copiedPitch]"),
                         ["private", .125, None, None])
        self.assertFalse(p.locator("#libraryOpen").is_visible())
        press("o")
        self.assertFalse(p.locator("#inputGuitar").is_visible())

    def test_library_offers_the_detected_bend_on_first_visit(self):
        samples, notes, _, _ = bent_pair(delay=18)
        paired = recording_data(samples, RATE, follow(samples, notes), "Unison")
        paired.update(pairs=True, versions=["Standard", "Double stops"])
        self.open_library([("unison", paired)])
        p = self.page
        for key in ["/", "3", "0"]:
            p.keyboard.press(key)
        p.wait_for_function("!audio.paused")
        self.assertEqual(p.evaluate("[looping,speed,song.cue.strings]"), [True, .5, [2, 1]])

    def test_temporal_worker_matches_numpy_with_and_without_simd(self):
        for architecture in ["temporal", "extended"]:
            with self.subTest(architecture=architecture):
                self.check_worker(architecture)

    def test_ensemble_worker_combines_different_input_grids(self):
        self.check_worker("extended", Network(fundamental_model()))

    def check_worker(self, architecture, second=None):
        layout = LAYOUTS[architecture]
        rng = np.random.default_rng(42)
        layers = []
        channels = layout.partials.shape[1] + 1
        for i, size in enumerate(layout.kernels):
            width = 8 if i == len(layout.kernels) - 1 else layout.width
            shape = (size, size, channels, width)
            kernel = rng.normal(0, 1 / np.sqrt(size * size * channels), shape).astype("f")
            layers.append((kernel, rng.normal(0, .05, width).astype("f")))
            channels = width
        model = Network(layers, architecture, second=second)
        # Exercise the worker across the 128-frame boundary and both file ends.
        features = (np.arange(139 * 648, dtype="f").reshape(139, 648) % 71) / 13
        expected = predict(features, model)[[0, 93, 126, 127, 128, 129, 138]]
        payload = package(model)
        actual = self.page.evaluate("""async model=>{
          const test=`
            self.onmessage=({data:model})=>{
              const x=Float32Array.from({length:139*648},(_,i)=>i%71/13);
              const modes=[];
              for(const fast of model.simd?[true,false]:[false]){
                if(!fast)delete model.simd;
                if(Boolean(accelerator(model))!==fast)throw new Error("Unexpected convolution backend");
                let last=0;
                const y=predict(x,model,f=>{
                  if(f<last||f>1)throw new Error("Invalid progress");
                  last=f;
                });
                if(last!==1)throw new Error("Missing completion");
                modes.push([0,93,126,127,128,129,138].map(i=>Array.from(y.slice(i*47*8,(i+1)*47*8))));
              }
              self.postMessage(modes);
            };`;
          const url=URL.createObjectURL(new Blob([$("transcriber").textContent,test],{type:"text/javascript"}));
          const worker=new Worker(url);
          try{
            return await new Promise((resolve,reject)=>{
              worker.onmessage=e=>resolve(e.data);
              worker.onerror=e=>reject(new Error(e.message));
              worker.postMessage(model);
            });
          }finally{worker.terminate();URL.revokeObjectURL(url)}
        }""", payload)
        self.assertEqual(len(actual), 2 if "simd" in payload else 1)
        for output in actual:
            np.testing.assert_allclose(np.asarray(output).reshape(expected.shape), expected, atol=1e-5)

    def test_double_stop_worker_follows_the_lower_string_into_unison(self):
        p = self.page
        p.keyboard.press("u")
        self.assertTrue(p.locator("#pairsMode").is_checked())
        self.assertFalse(p.locator("#leadMode").is_checked())
        p.keyboard.press("g")
        self.assertFalse(p.locator("#pairsMode").is_checked())
        p.locator("#pairsMode").focus()
        p.keyboard.press("Space")
        self.assertTrue(p.locator("#pairsMode").is_checked())
        self.assertFalse(p.locator("#leadMode").is_checked())
        p.keyboard.press("Escape")
        p.wait_for_function("!importer.open")
        for interval, exercise in [(2, 7), (5, 4)]:
            audio, notes, _, _ = bent_pair(interval, delay=18, exercise=exercise)
            if exercise == 4:
                notes[1] = TimedNote(.38, 67, 2, 3.2)
            samples = audio.astype("<f4")
            expected = recording_data(samples, RATE, follow(samples, notes), "Pair")["notes"]
            payload = dict(data=base64.b64encode(samples.tobytes()).decode(),
                           notes=[dict(t=n.time, end=n.end, midi=n.midi, fret=n.fret, string=n.string)
                                  for n in notes])
            actual = p.evaluate("""async event=>{
              const entry=`self.onmessage=({data:{data,notes}})=>{
                const audio=new Float32Array(Uint8Array.from(atob(data),b=>b.charCodeAt(0)).buffer);
                self.postMessage(track(audio,notes,false,null,true));
              };`;
              const url=URL.createObjectURL(new Blob([$("transcriber").textContent,entry],{type:"text/javascript"}));
              const worker=new Worker(url);
              try{
                return await new Promise((resolve,reject)=>{
                  worker.onmessage=e=>resolve(e.data);
                  worker.onerror=e=>reject(new Error(e.message));
                  worker.postMessage(event);
                });
              }finally{worker.terminate();URL.revokeObjectURL(url)}
            }""", payload)
            self.assertEqual(len(actual), 2)
            for source, result in zip(expected, actual, strict=True):
                np.testing.assert_allclose(result.pop("curve"), source.pop("curve"), atol=.002)
                self.assertEqual(result, source)

    def test_double_stop_loop_compares_the_same_moment_and_isolates_each_string(self):
        samples, notes, _, _ = bent_pair(delay=18)
        with patch("fretline.electric_study.recording", return_value=samples), \
                patch("fretline.electric_study.transcribe", side_effect=[notes, follow(samples, notes)]) as decode, \
                patch("fretline.electric_study.reference", return_value={"11": notes}):
            data = comparison(Path(), None, self.model, piece=11, pairs=True)
        self.assertEqual([call.kwargs for call in decode.call_args_list], [{"pairs": False}, {"pairs": True}])
        self.assertNotIn("audio", data["partner"])
        path = self.path.with_name("double-stops.html")
        path.write_text(document(data, self.model))
        p = self.page
        p.goto(path.as_uri())
        p.wait_for_function("audio.readyState>=2")
        self.assertEqual(p.evaluate("[song.part,looping,centsView,speed,song.cue.strings]"),
                         ["Double stops", True, False, .5, [2, 1]])
        p.keyboard.press("Space")
        p.wait_for_function("audio.currentTime>.44")
        p.keyboard.press("4")
        p.wait_for_function("!audio.paused && audio.readyState>=2")
        self.assertEqual(p.evaluate("[mode,soloString]"), ["curve", 2])
        first = p.evaluate("audio.src")
        p.keyboard.press("5")
        p.wait_for_function("audio.readyState>=2")
        self.assertNotEqual(first, p.evaluate("audio.src"))
        self.assertEqual(p.locator("#soloHeld").get_attribute("aria-pressed"), "true")
        p.keyboard.press("r")
        p.wait_for_function("audio.readyState>=2")
        self.assertEqual(p.evaluate("[song.part,looping,speed,soloString]"), ["Standard", True, .5, 1])
        p.keyboard.press("3")
        self.assertIsNone(p.evaluate("soloString"))
        p.keyboard.press("Escape")
        p.keyboard.press("Home")
        p.keyboard.press("Control+k")
        p.locator("#search").fill("loop the detected")
        p.keyboard.press("Enter")
        self.assertAlmostEqual(p.evaluate("audio.currentTime"), .38, delta=.002)
        self.assertTrue(p.evaluate("looping"))
        p.keyboard.press("r")
        p.wait_for_function("audio.readyState>=2")
        p.evaluate("""()=>{
          const {versions,part,partner,...take}=song;
          loadRecording({...take,title:"Local pair"});
        }""")
        self.assertFalse(p.evaluate("looping"))
        self.assertFalse(p.locator("#readings").is_visible())
        self.assertFalse(p.locator("#accompaniment").is_visible())
        self.assertTrue(p.locator("#cue").is_visible())
        p.keyboard.press("y")
        p.keyboard.press("4")
        p.wait_for_function("audio.readyState>=2")
        p.keyboard.press("e")
        p.keyboard.press("3")
        self.assertEqual(p.evaluate("[soloString,song.cue.strings]"), [3, [3, 1]])
        p.keyboard.press("Escape")
        p.keyboard.press("Control+z")
        self.assertEqual(p.evaluate("[soloString,song.cue.strings]"), [2, [2, 1]])

    def fake_microphone(self, mode="tone"):
        # Route a Web Audio oscillator into the recorder without requesting a device.
        self.page.evaluate("""mode=>{
          window.requests=0;
          Object.defineProperty(navigator,"mediaDevices",{value:{
            async getUserMedia(options){
              window.requests++;
              window.inputOptions=options;
              if(mode==="denied")throw new DOMException("Denied","NotAllowedError");
              const context=new AudioContext();
              const oscillator=context.createOscillator(),gain=context.createGain();
              const destination=context.createMediaStreamDestination();
              oscillator.frequency.value=440;
              gain.gain.value=mode==="silence"?0:.25;
              oscillator.connect(gain).connect(destination);
              oscillator.start();
              window.fakeTrack=destination.stream.getAudioTracks()[0];
              if(mode==="pending")return new Promise(resolve=>window.allow=()=>resolve(destination.stream));
              return destination.stream;
            }
          }});
        }""", mode)

    def test_live_tuner_records_pcm_stops_input_and_transcribes_locally(self):
        p = self.page
        self.fake_microphone()
        p.keyboard.press("n")
        self.assertEqual(p.evaluate("requests"), 0)
        self.assertEqual(p.evaluate("document.activeElement.id"), "micStart")
        p.keyboard.press("Space")
        p.wait_for_function('capture?.length>capture?.rate*.4 && $("micPitch").textContent==="A4"')
        self.assertIn("0¢", p.locator("#micOffset").text_content())
        self.assertFalse(p.evaluate("inputOptions.audio.echoCancellation"))
        p.keyboard.press("Space")
        p.wait_for_function('!$("micUse").hidden')
        self.assertEqual(p.evaluate("fakeTrack.readyState"), "ended")
        self.assertEqual(p.evaluate("song.title"), "Initial take")
        with p.expect_download() as wav:
            p.keyboard.press("w")
        samples, rate = read_audio(str(wav.value.path()))
        self.assertGreater(len(samples), rate * 0.35)
        self.assertAlmostEqual(float(np.max(samples)), 0.25, delta=0.015)
        p.keyboard.press("t")
        p.wait_for_function('!importer.open || $("fileError").textContent')
        self.assertFalse(p.locator("#fileError").text_content())
        self.assertEqual(p.evaluate("song.title"), "Guitar take")
        self.assertTrue(p.evaluate("notes.some(n=>n.midi===69)"))
        self.assertTrue(p.evaluate("!capture && !previewUrl && !takeFile"))

    def test_recorder_stops_late_permission(self):
        p = self.page
        self.fake_microphone("pending")
        p.locator("#record").click()
        p.locator("#micStart").click()
        p.wait_for_function("typeof window.allow==='function'")
        p.keyboard.press("Escape")
        p.evaluate("allow()")
        p.wait_for_function("fakeTrack.readyState==='ended'")
        self.assertEqual(p.evaluate("document.activeElement.id"), "record")
        self.assertFalse(p.evaluate("importer.open"))

    def test_unplugging_preserves_audio_and_back_returns_to_review(self):
        p = self.page
        self.fake_microphone()
        for key in ["e", "3", "Escape", "n", "Space"]:
            p.keyboard.press(key)
        p.wait_for_function("capture?.length>capture?.rate*.2")
        p.evaluate('fakeTrack.dispatchEvent(new Event("ended"))')
        p.wait_for_function('!$("micUse").hidden')
        self.assertEqual(p.evaluate("fakeTrack.readyState"), "ended")
        p.keyboard.press("t")
        self.assertTrue(p.locator("#unsaved").is_visible())
        p.keyboard.press("Escape")
        self.assertTrue(p.locator("#micSave").is_visible())
        self.assertFalse(p.locator("#replace").is_visible())
        self.assertEqual(p.evaluate("document.activeElement.id"), "micUse")
        p.keyboard.press("Escape")
        self.assertTrue(p.evaluate("!importer.open && !takeFile && !previewUrl"))
        self.assertEqual(p.evaluate("notes[0].string"), 3)

    def test_failed_take_can_be_saved_or_discarded(self):
        p = self.page
        self.fake_microphone("silence")
        p.keyboard.press("i")
        p.keyboard.press("n")
        p.keyboard.press("Space")
        p.wait_for_function('capture?.length>capture?.rate*.3')
        p.keyboard.press("Space")
        p.wait_for_function('!$("micUse").hidden')
        p.keyboard.press("t")
        p.wait_for_function('$("fileError").textContent.length>0')
        self.assertEqual(p.evaluate("fakeTrack.readyState"), "ended")
        self.assertTrue(p.locator("#micSave").is_visible())
        p.keyboard.press("n")
        self.assertTrue(p.evaluate("!takeFile && !previewUrl"))
        p.keyboard.press("Space")
        p.wait_for_function('capture?.length>0')
        p.keyboard.press("Escape")
        self.assertEqual(p.evaluate("fakeTrack.readyState"), "ended")
        self.assertEqual(p.evaluate("song.title"), "Initial take")
        self.assertIsNone(p.evaluate("studioModel.profile"))

    def test_denied_permission_preserves_the_current_take(self):
        p = self.page
        self.fake_microphone("denied")
        p.keyboard.press("n")
        p.keyboard.press("Space")
        p.wait_for_function('$("fileError").textContent.includes("denied")')
        self.assertTrue(p.evaluate("capture===null"))
        p.keyboard.press("Escape")
        self.assertEqual(p.evaluate("song.title"), "Initial take")

    def test_pitch_comparison_counts_timing_errors_and_missing_frames(self):
        p = self.page
        result = p.evaluate("""()=>{
          const reference={curve:Array(23).fill(57)};
          const take={curve:[57,57,...Array(10).fill(57.2),...Array(5).fill(57.5)]};
          return comparePitch(reference,take);
        }""")
        self.assertEqual(result["coverage"], 75)
        self.assertEqual(result["score"], 50)
        self.assertAlmostEqual(result["mean"], 30)
        self.assertIsNone(result["rows"][20]["delta"])
        self.assertFalse(result["rows"][-1]["scored"])

    def test_practice_uses_pick_time_for_bends_and_releases(self):
        p = self.page
        p.keyboard.press("f")
        hints = p.evaluate("""()=>{
          const note=(rise,release)=>({midi:57,bend:200,curve:Array.from({length:100},
            (_,i)=>i>=rise&&i<release?59:57)});
          const target=note(20,70);
          return [note(32,70),note(20,50),note(20,70)].map(n=>{
            n.curve[13]=59;
            compareRecording(new Blob(),{notes:[n]});
            return practiceHint(target,n,comparePitch(target,n));
          });
        }""")
        self.assertIn("bend about 120 ms late", hints[0])
        self.assertIn("release about 200 ms early", hints[1])
        self.assertIn("within 5¢", hints[2])

    def test_slide_practice_measures_the_landing_from_the_pick(self):
        p = self.page
        p.keyboard.press("f")
        hints = p.evaluate("""()=>{
          const note=(land,slide=-3)=>({midi:62,slide,string:3,fret:7,curve:Array.from({length:65},
            (_,i)=>i>=land||i===15?62+slide:62)});
          const target=note(35);
          return [note(25),note(44),note(35),note(35,2),note(35,0)].map(n=>{
            compareRecording(new Blob(),{notes:[n]});
            return practiceHint(target,n,comparePitch(target,n));
          });
        }""")
        self.assertIn("100 ms early", hints[0])
        self.assertIn("90 ms late", hints[1])
        self.assertIn("within 50 ms", hints[2])
        self.assertIn("fret 7 to 4", hints[3])
        self.assertIn("No clear slide", hints[4])

    def test_matching_a_file_preserves_edits_and_leaves_the_reply_out_of_the_copy(self):
        p = self.page
        for key in ["e", "3", "Escape", "f"]:
            p.keyboard.press(key)
        self.assertEqual(p.evaluate("document.activeElement.id"), "playTarget")
        self.assertIn("String 3", p.locator("#practiceTitle").text_content())
        p.keyboard.press("Control+k")
        self.assertEqual(p.evaluate("document.activeElement.id"), "search")
        p.locator("#search").fill("compare a local recording")
        p.keyboard.press("Enter")
        self.assertTrue(p.locator("#import").is_visible())
        self.assertFalse(p.locator("#leadChoice").is_visible())
        t = np.arange(RATE) / RATE
        data = wav_bytes(tone(224) * np.exp(-(t - 0.1) * 4))
        p.locator("#localFile").set_input_files({"name": "reply.wav", "mimeType": "audio/wav", "buffer": data})
        p.wait_for_function('!importer.open || $("fileError").textContent || !$("unsaved").hidden')
        self.assertFalse(p.evaluate("importer.open"))
        self.assertIn("sharp", p.locator("#practiceHint").text_content())
        self.assertEqual(p.locator("#practiceOther").text_content(), "Your take")
        with p.expect_download() as compare:
            p.keyboard.press("c")
        with compare.value.path().open() as output:
            rows = list(csv.DictReader(output))
        self.assertAlmostEqual(float(rows[12]["difference_cents"]), 31, delta=2)
        p.keyboard.press("u")
        self.assertEqual(p.locator("#practiceOther").text_content(), "Straight tab")
        p.keyboard.press("u")
        p.keyboard.press("2")
        p.wait_for_function("!practiceState.media.paused")
        p.keyboard.press("Escape")
        self.assertTrue(p.evaluate("!practice.open && !practiceState"))
        self.assertEqual(p.evaluate("notes[0].string"), 3)
        self.assertEqual(p.evaluate("song.title"), "Initial take")
        with p.expect_download() as saved:
            p.keyboard.press("Control+s")
        text = saved.value.path().read_text()
        self.assertNotIn(base64.b64encode(data).decode(), text)
        p.keyboard.press("Control+z")
        self.assertEqual(p.evaluate("notes[0].string"), 4)

    def test_practice_microphone_and_escape_return_focus_to_the_match_controls(self):
        p = self.page
        self.fake_microphone()
        p.locator("#practiceOpen").click()
        p.locator("#recordAttempt").click()
        self.assertEqual(p.evaluate("requests"), 0)
        self.assertFalse(p.locator("#leadChoice").is_visible())
        p.keyboard.press("Space")
        p.wait_for_function("capture?.length>capture?.rate*.6")
        p.keyboard.press("Space")
        p.wait_for_function('!$("micUse").hidden')
        self.assertIn("Compare", p.locator("#micUse").text_content())
        p.keyboard.press("t")
        p.wait_for_function('!importer.open || $("fileError").textContent')
        self.assertFalse(p.locator("#fileError").text_content())
        self.assertEqual(p.evaluate("document.activeElement.id"), "recordAttempt")
        self.assertEqual(p.evaluate("fakeTrack.readyState"), "ended")
        self.assertIn("A4", p.locator("#practiceHint").text_content())
        self.assertIn("A3", p.locator("#practiceHint").text_content())
        p.keyboard.press("Escape")
        self.assertEqual(p.evaluate("document.activeElement.id"), "practiceOpen")

    def test_transfer_uses_only_the_reply_pitch_and_keeps_the_measured_practice_target(self):
        p = self.page
        original = p.evaluate("notes[0]")
        p.keyboard.press("f")
        self.assertFalse(p.locator("#useAttempt").is_visible())
        p.keyboard.press("o")
        t = np.arange(RATE) / RATE
        take = wav_bytes(tone(448) * np.exp(-4 * t))
        p.locator("#localFile").set_input_files({"name": "reply.wav", "mimeType": "audio/wav", "buffer": take})
        p.wait_for_function('!importer.open || $("fileError").textContent')
        self.assertFalse(p.locator("#fileError").text_content())
        self.assertEqual(p.evaluate("practiceState.reply.note.midi"), 69)
        p.locator("#useAttempt").click()
        self.assertTrue(p.evaluate("shape.open && practice.open"))
        self.assertEqual(p.evaluate("shaping.name"), "Your take")
        self.assertAlmostEqual(p.evaluate("shaping.draft.curve[15]"), 57.31, delta=.03)
        p.keyboard.press("Enter")
        p.wait_for_function("!shape.open")
        self.assertEqual(p.evaluate("document.activeElement.id"), "useAttempt")
        self.assertEqual(p.evaluate("practiceState.target.note.curve"), original["curve"])
        self.assertAlmostEqual(p.evaluate("notes[0].curve[15]"), 57.31, delta=.03)
        p.keyboard.press("Escape")
        with p.expect_download() as saved:
            p.keyboard.press("Control+s")
        self.assertNotIn(base64.b64encode(take).decode(), saved.value.path().read_text())
        p.keyboard.press("r")
        self.assertTrue(p.evaluate("hasEdits()"))
        p.keyboard.press("r")
        p.keyboard.press("Control+z")
        self.assertEqual(p.evaluate("notes[0]"), original)
        self.assertFalse(p.evaluate("hasEdits()"))
        self.assertFalse(p.evaluate("practice.open"))

    def test_practice_navigation_preserves_the_timeline_on_a_small_screen(self):
        p = self.page
        p.set_viewport_size({"width": 390, "height": 844})
        p.keyboard.press("r")
        p.wait_for_function("audio.readyState>=2")
        p.keyboard.press("f")
        self.assertEqual(p.evaluate("practiceState.indices.length"), 2)
        self.assertTrue(p.locator("#practicePrevious").is_disabled())
        p.keyboard.press("k")
        self.assertTrue(p.locator("#practiceNext").is_disabled())
        first = p.locator("#practiceTitle").text_content()
        p.keyboard.press("j")
        self.assertNotEqual(p.locator("#practiceTitle").text_content(), first)
        self.assertTrue(p.evaluate("practice.scrollWidth<=practice.clientWidth"))
        p.keyboard.press("s")
        self.assertEqual(p.evaluate("practiceState.speed"), 0.75)
        p.keyboard.press("1")
        p.wait_for_function("!practiceState.media.paused")
        p.keyboard.press("o")
        self.assertTrue(p.evaluate("practiceState.media.paused"))
        p.keyboard.press("Escape")
        self.assertTrue(p.evaluate("practice.open && !importer.open"))
        p.keyboard.press("Escape")
        self.assertEqual(p.evaluate("audio.currentTime"), 0)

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

    def test_two_tabs_share_one_recording_and_keep_their_own_edits(self):
        old = [TimedNote(.1, 57, 4, .6)]
        new = [TimedNote(.1, 57, 3, .6)]
        with patch("fretline.electric_study.recording", return_value=tone()), \
                patch("fretline.electric_study.transcribe", side_effect=[old, new]), \
                patch("fretline.electric_study.reference", return_value={"09": new}):
            data = comparison(Path(), None, self.model)
        path = self.path.with_name("versions.html")
        path.write_text(document(data, self.model))
        p = self.page
        p.goto(path.as_uri())
        p.wait_for_function("audio.readyState>=2")
        self.assertEqual(p.evaluate("song.part"), "Electric")
        self.assertIn("1 of 1", p.locator("#positionScore").text_content())
        self.assertFalse(p.locator("#accompaniment").is_visible())
        p.keyboard.press("k")
        p.keyboard.press("l")
        p.keyboard.press("r")
        p.wait_for_function("audio.readyState>=2")
        self.assertAlmostEqual(p.evaluate("audio.currentTime"), .1, delta=.002)
        self.assertTrue(p.evaluate("looping"))
        self.assertIn("MIDI pickup used string 3", p.locator("#difference").text_content())
        self.assertIn("0 of 1", p.locator("#positionScore").text_content())
        p.keyboard.press("v")
        p.keyboard.press("4")
        self.assertEqual(p.evaluate("mix"), "single")
        p.keyboard.press("e")
        self.assertEqual(p.locator("#strings .reference").get_attribute("title"), "MIDI pickup position")
        p.keyboard.press("3")
        p.keyboard.press("Escape")
        self.assertIn("1 of 1", p.locator("#positionScore").text_content())
        p.locator("#rhythmPart").click()
        self.assertFalse(p.evaluate("undoStack.length"))
        p.keyboard.press("Control+k")
        p.locator("#search").fill("compact tab")
        p.keyboard.press("Enter")
        self.assertTrue(p.evaluate("undoStack.length"))
        with p.expect_download() as saved:
            p.keyboard.press("Control+s")
        copy = self.path.with_name("paired-copy.html")
        saved.value.save_as(copy)
        self.assertEqual(copy.read_text().count(data["audio"]), 1)
        p.goto(copy.as_uri())
        self.assertEqual(p.evaluate("[song.part,notes[0].string]"), ["Compact", 3])
        p.keyboard.press("r")
        p.wait_for_function("audio.readyState>=2")
        self.assertEqual(p.evaluate("[song.part,notes[0].string]"), ["Electric", 3])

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

    def test_worker_and_python_keep_ringing_notes_on_separate_strings(self):
        logits = activations((1, 43, 69, 1), (5, 20, 50, 4), (10, 43, 67, 1), (10, 44, 45, 5))
        expected = decode(logits, 1)
        payload = base64.b64encode(logits.astype("<f4").tobytes()).decode()
        actual = self.page.evaluate("""data=>new Promise((resolve,reject)=>{
          const src=$("transcriber").textContent+`
            self.onmessage=({data:{logits,model}})=>{
              const raw=Uint8Array.from(atob(logits),c=>c.charCodeAt(0));
              postMessage(decode(new Float32Array(raw.buffer),model,1));
            };
          `;
          const url=URL.createObjectURL(new Blob([src],{type:"text/javascript"}));
          const worker=new Worker(url);
          worker.onmessage=e=>{worker.terminate();URL.revokeObjectURL(url);resolve(e.data)};
          worker.onerror=e=>reject(new Error(e.message));
          worker.postMessage({logits:data,model:studioModel});
        })""", payload)
        self.assertEqual(actual, [dict(t=n.time, end=n.end, midi=n.midi, string=n.string, fret=n.fret)
                                  for n in expected])

    def test_worker_and_python_agree_on_an_octave_with_vibrato(self):
        p = self.page
        p.evaluate("""()=>{
          $("transcriber").textContent+=`
            decode=()=>[{t:.1,midi:57,string:4,fret:7,end:1.1},
                        {t:.1,midi:69,string:1,fret:5,end:1.1}];
          `;
        }""")
        data = wav_bytes(octave_vibrato())
        samples, rate = read_audio(io.BytesIO(data))
        notes = [TimedNote(.1, 57, 4, 1.1), TimedNote(.1, 69, 1, 1.1)]
        expected = recording_data(samples, rate, notes, "Octaves")["notes"]
        p.keyboard.press("o")
        p.locator("#localFile").set_input_files({"name": "octaves.wav", "mimeType": "audio/wav", "buffer": data})
        p.wait_for_function('!importer.open || $("fileError").textContent')
        self.assertFalse(p.locator("#fileError").text_content())
        observed = p.evaluate("notes.map(n=>n.curve)")
        np.testing.assert_allclose(observed, [n["curve"] for n in expected], atol=.001)

    def test_lead_worker_distinguishes_a_sustained_rise_from_a_change_of_fret(self):
        p = self.page
        # Give both signals the same two proposed attacks before tracking.
        p.evaluate("""()=>{
          $("transcriber").textContent+=`
            decode=()=>[{t:.1,midi:69,string:1,fret:5,end:1.05},
                        {t:.3,midi:70,string:1,fret:6,end:1.1}];
          `;
        }""")
        time = np.arange(RATE) / RATE
        for width, attacks in ((.14, [69]), (.04, [69, 70])):
            slide = np.clip((time - .2) / width + .5, 0, 1)
            data = wav_bytes(moving_note(slide))
            p.keyboard.press("g")
            p.locator("#localFile").set_input_files({"name": "rise.wav", "mimeType": "audio/wav", "buffer": data})
            p.wait_for_function('!importer.open || $("fileError").textContent')
            self.assertFalse(p.locator("#fileError").text_content())
            self.assertEqual(p.evaluate("notes.map(n=>n.midi)"), attacks)
            if len(attacks) == 1:
                self.assertAlmostEqual(p.evaluate("notes[0].bend"), 100, delta=5)

    def test_lead_worker_keeps_the_pick_through_the_last_fret_of_a_slide(self):
        p = self.page
        samples, picks = fret_run(-7)
        p.evaluate(r"""picks=>{
          $("transcriber").textContent+="\ndecode=()=>"+JSON.stringify(picks)+";";
        }""", [dict(t=n.time, end=n.end, midi=n.midi, string=n.string, fret=n.fret) for n in picks])
        p.keyboard.press("g")
        p.locator("#localFile").set_input_files({"name": "slide.wav", "mimeType": "audio/wav",
                                                 "buffer": wav_bytes(samples)})
        p.wait_for_function('!importer.open || $("fileError").textContent')
        self.assertFalse(p.locator("#fileError").text_content())
        self.assertEqual(p.evaluate("notes.map(n=>[n.t,n.midi,n.string,n.fret,n.slide])"), [[.1, 62, 4, 12, -7]])
        self.assertAlmostEqual(p.evaluate("notes[0].curve.at(-9)"), 55, delta=.05)

    def test_lead_worker_finds_the_fret_under_a_prebend_and_compares_release_time(self):
        p = self.page
        samples, picks, _ = tension_note("prebend", 62, 2, .14, 1, .32, np.random.default_rng(27))
        p.evaluate(r"""picks=>{
          $("transcriber").textContent+="\ndecode=()=>"+JSON.stringify(picks)+";";
        }""", [dict(t=n.time, end=n.end, midi=n.midi, string=n.string, fret=n.fret) for n in picks])
        p.keyboard.press("g")
        p.locator("#localFile").set_input_files({"name": "drop.wav", "mimeType": "audio/wav",
                                                 "buffer": wav_bytes(samples)})
        p.wait_for_function('!importer.open || $("fileError").textContent')
        self.assertFalse(p.locator("#fileError").text_content())
        note, = p.evaluate("notes")
        self.assertEqual((note["midi"], note["fret"], note["bend"]), (62, 3, 0))
        self.assertAlmostEqual(note["prebend"], 200, delta=5)
        p.keyboard.press("f")
        hint = p.evaluate("""()=>{
          const ref=notes[0],n={...ref,curve:Array(16).fill(64).concat(ref.curve)};
          compareRecording(new Blob(),{notes:[n]});
          return practiceHint(ref,n,comparePitch(ref,n));
        }""")
        self.assertIn("160 ms late", hint)

    def test_lead_worker_recovers_a_fast_bend_from_the_destination_pitch(self):
        p = self.page
        p.evaluate("""()=>{
          $("transcriber").textContent+=`
            decode=()=>[{t:.18,midi:65,string:3,fret:10,end:.26}];
          `;
        }""")
        samples = quick_pluck("bend", 62, 3, .16, False, np.random.default_rng(117))
        p.keyboard.press("g")
        p.locator("#localFile").set_input_files({"name": "fast.wav", "mimeType": "audio/wav",
                                                 "buffer": wav_bytes(samples)})
        p.wait_for_function('!importer.open || $("fileError").textContent')
        self.assertFalse(p.locator("#fileError").text_content())
        self.assertEqual(p.evaluate("notes.map(n=>[n.t,n.midi,n.string,n.fret])"), [[.1, 62, 3, 7]])
        self.assertAlmostEqual(p.evaluate("notes[0].bend"), 300, delta=8)

    def test_bend_uses_the_corrected_string_in_the_tab_and_pitch_exports(self):
        p = self.page
        p.evaluate("""profile=>{
          setProfile(profile);
          $("transcriber").textContent+=`
            decode=()=>[{t:.1,midi:62,string:2,fret:3,end:.38}];
          `;
        }""", list(BEND_STRETCH))
        samples, _ = moving_string(62, BEND_STRETCH[2])
        p.keyboard.press("g")
        p.locator("#localFile").set_input_files({"name": "bend.wav", "mimeType": "audio/wav",
                                                 "buffer": wav_bytes(samples)})
        p.wait_for_function('!importer.open || $("fileError").textContent')
        self.assertFalse(p.locator("#fileError").text_content())
        self.assertEqual(p.evaluate("notes.map(n=>[n.midi,n.string,n.fret])"), [[62, 3, 7]])
        for key in ("t", "c"):
            with p.expect_download() as tab:
                p.keyboard.press(key)
            with tab.value.path().open() as output:
                rows = list(csv.DictReader(output))
            self.assertEqual({(r["string"], r["fret"]) for r in rows}, {("3", "7")})

    def test_lead_worker_follows_the_top_of_a_short_release(self):
        p = self.page
        p.evaluate("""()=>{
          $("transcriber").textContent+=`
            decode=()=>[{t:.1,midi:62,string:3,fret:7,end:.26}];
          `;
        }""")
        samples, truth = render("release", 62, 2, .16, False, np.random.default_rng(117))
        p.keyboard.press("g")
        p.locator("#localFile").set_input_files({"name": "release.wav", "mimeType": "audio/wav",
                                                 "buffer": wav_bytes(samples)})
        p.wait_for_function('!importer.open || $("fileError").textContent')
        self.assertFalse(p.locator("#fileError").text_content())
        self.assertAlmostEqual(p.evaluate("notes[0].bend"), 200, delta=4)
        np.testing.assert_allclose(p.evaluate("notes[0].curve.slice(2,14)"), truth[2:-2], atol=.04)

    def test_worker_detects_two_vibrato_pulses_and_rejects_a_trill(self):
        p = self.page
        p.evaluate("""()=>{
          $("transcriber").textContent+=`
            decode=()=>[{t:.1,midi:64,string:3,fret:9,end:.41}];
          `;
        }""")
        for kind in ("steady", "trill"):
            samples, _ = pulse_train(kind, 64, 7.5, .24, 0, False, np.random.default_rng(405))
            p.keyboard.press("g")
            p.locator("#localFile").set_input_files({"name": kind + ".wav", "mimeType": "audio/wav",
                                                     "buffer": wav_bytes(samples)})
            p.wait_for_function('!importer.open || $("fileError").textContent')
            self.assertFalse(p.locator("#fileError").text_content())
            if kind == "steady":
                self.assertAlmostEqual(p.evaluate("notes[0].vibrato"), 7.5, delta=.2)
                self.assertAlmostEqual(p.evaluate("notes[0].depth"), 24, delta=3)
            else:
                self.assertEqual(p.evaluate("[notes[0].vibrato,notes[0].depth]"), [0, 0])

    def test_lead_mode_matches_python_and_exports_vibrato_depth(self):
        p = self.page
        t = np.arange(RATE) / RATE
        data = wav_bytes(moving_note(0.18 * np.sin(2 * np.pi * 6 * t)))
        samples, rate = read_audio(io.BytesIO(data))
        expected = transcribe_lead(samples, rate, self.model)
        self.assertTrue(any(n.vibrato for n in expected))
        p.keyboard.press("g")
        self.assertTrue(p.locator("#leadMode").is_checked())
        p.keyboard.press("g")
        self.assertFalse(p.locator("#leadMode").is_checked())
        p.locator("#leadMode").focus()
        p.keyboard.press("Space")
        self.assertTrue(p.locator("#leadMode").is_checked())
        p.locator("#localFile").set_input_files({"name": "vibrato.wav", "mimeType": "audio/wav", "buffer": data})
        p.wait_for_function('!importer.open || $("fileError").textContent')
        self.assertFalse(p.locator("#fileError").text_content())
        self.assertTrue(p.evaluate("song.lead"))
        self.assertTrue(p.evaluate("centsView"))
        self.assertEqual(p.locator("#view").get_attribute("aria-pressed"), "true")
        self.assertEqual(p.evaluate("notes.map(n=>[n.t,n.midi,n.string,n.end,n.bend,n.vibrato,n.depth])"),
                         [[n.time, n.midi, n.string, n.end, n.bend, n.vibrato, n.depth] for n in expected])
        reference = recording_data(samples, rate, expected, "vibrato")
        self.assertEqual(p.evaluate("notes.map(n=>n.levels)"), [n["levels"] for n in reference["notes"]])
        self.assertEqual(p.evaluate("notes.map(n=>n.velocity)"), [n["velocity"] for n in reference["notes"]])
        self.assertTrue(p.evaluate("bytes=>song.midi===bytes", reference["midi"]))
        self.assertIn("Hz", p.locator("#markers").text_content())
        with p.expect_download() as tab:
            p.keyboard.press("t")
        with tab.value.path().open() as output:
            rows = list(csv.DictReader(output))
        self.assertEqual([int(row["possible_vibrato_depth_cents"] or 0) for row in rows],
                         [n.depth for n in expected])
        p.keyboard.press("z")
        p.wait_for_function('takeSound && mode==="tab" && audio.readyState>=2')
        self.assertEqual(p.evaluate("[takeAudio.samples.length,takeAudio.rate]"), [len(samples), RATE])
        p.keyboard.press("x")
        p.keyboard.press("z")
        self.assertTrue(p.evaluate("!shaping.take && takeSound"))
        p.keyboard.press("Escape")
        p.keyboard.press("n")
        self.assertTrue(p.locator("#leadMode").is_checked())
        p.keyboard.press("Escape")
        p.keyboard.press("i")
        self.assertFalse(p.locator("#leadChoice").is_visible())

    def test_retuned_stereo_import_preserves_channels_and_dry_samples(self):
        p = self.page
        t = np.arange(RATE) / RATE
        left = moving_note(.18 * np.sin(2 * np.pi * 6 * t))
        frame = np.rint(left * 14000).astype("<i2")
        stereo = np.column_stack((frame * 2, frame))
        data = io.BytesIO()
        with wave.open(data, "wb") as source:
            source.setparams((2, 2, RATE, 0, "NONE", "not compressed"))
            source.writeframes(stereo.tobytes())
        p.keyboard.press("g")
        p.locator("#localFile").set_input_files({"name": "stereo.wav", "mimeType": "audio/wav",
                                                "buffer": data.getvalue()})
        p.wait_for_function('!importer.open || $("fileError").textContent')
        self.assertFalse(p.locator("#fileError").text_content())
        p.keyboard.press("z")
        p.wait_for_function('takeSound && mode==="tab"')

        def export():
            with p.expect_download() as saved:
                p.keyboard.press("w")
            with wave.open(str(saved.value.path())) as wav:
                self.assertEqual((wav.getnchannels(), wav.getframerate(), wav.getnframes()), (2, RATE, len(stereo)))
                return np.frombuffer(wav.readframes(len(stereo)), "<i2").reshape(-1, 2)

        straight = export()
        self.assertFalse(np.array_equal(straight, stereo))
        np.testing.assert_allclose(straight[:, 0], 2 * straight[:, 1], atol=1)
        p.keyboard.press("3")
        np.testing.assert_array_equal(export(), stereo)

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

    def test_three_strings_play_the_same_pitch_without_calibration(self):
        examples = np.array([STRETCH, np.array(STRETCH) * 2.2])
        model = Network(self.model, string_profiles=examples)
        path = self.path.with_name("profiles.html")
        path.write_text(document(fixture(), model))
        p = self.page
        p.goto(path.as_uri())
        audio = wav_bytes(np.concatenate([np.r_[np.zeros(1600), pluck(64, s), np.zeros(1600)]
                                          for s in STRETCH[:3]]))
        samples, rate = read_audio(io.BytesIO(audio))
        self.assertEqual([n.string for n in transcribe(samples, rate, self.model)], [3, 3, 3])
        expected = transcribe(samples, rate, model)
        self.assertEqual([n.string for n in expected], [1, 2, 3])
        p.keyboard.press("o")
        p.locator("#localFile").set_input_files({"name": "E4.wav", "mimeType": "audio/wav",
                                                 "buffer": audio})
        p.wait_for_function('!importer.open || $("fileError").textContent')
        self.assertFalse(p.locator("#fileError").text_content())
        self.assertIsNone(p.evaluate("studioModel.profile"))
        self.assertIn("Estimated strings", p.locator("#detail").text_content())
        self.assertEqual(p.evaluate("notes.map(n=>[n.t,n.midi,n.string,n.end])"),
                         [[n.time, n.midi, n.string, n.end] for n in expected])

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
