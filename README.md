# Fretline Transcription

Fretline Transcription is a personal research project that turns a guitar recording into editable tablature. A neural network trained in PyTorch on GuitarSet detects overlapping notes and the string each one was played on, and a lead mode tracks bends, vibrato and slides. The result opens offline in a single HTML file with a fretboard view, and can be exported to MIDI or MusicXML.

![Fretline playing Rock in C# from GuitarSet, with scrolling tablature, pitch curves and the sounding frets highlighted](docs/media/rock-in-c-sharp.gif)

## Results

On 30 GuitarSet solos, the compact model scored **88.4% note F1** for pitch and onset, and **81.8% tab F1** when the string also had to be correct. We used player 04's recordings for [development and model selection](#neural-development-results) and excluded that guitarist from training.

## How to run

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and run the commands from the repository root. Each command uses Python 3.12 and installs its dependencies in an isolated environment.

### Download GuitarSet

Leave the two [GuitarSet v1.1.0](https://zenodo.org/records/3371780) archives zipped in `data/`. Fretline reads the microphone recordings and uses the per-string annotations for training and scoring.

```sh
mkdir -p data
for file in annotation.zip audio_mono-mic.zip
do
  curl -fL --retry 3 -C - "https://zenodo.org/records/3371780/files/$file?download=1" -o "data/$file"
done
```

### Train the model and build the studio

The first command trains the compact model on the CPU and saves it to `runs/neural.npz`. For GPU training, add `--device mps` on Apple Silicon or `--device cuda` on an NVIDIA GPU. The second command bundles the weights and both guitar parts into one HTML file.

```sh
uv run --no-project --python 3.12 --with torch==2.16.0 --with numpy python -m fretline.neural_benchmark --train --pitch
uv run --no-project --python 3.12 --with numpy --with wasmtime python -m fretline.player --studio --guitarset '04_Rock1-90-C#' --title 'Rock in C#' --output runs/Fretline.html
```

Open `runs/Fretline.html` in a browser and press **Space** to play. Press **R** to switch between solo and rhythm, or **?** for [keyboard shortcuts](#practice-player). The finished file works offline without Python or a server.

### Run the tests

The tests use synthetic signals and temporary archives. You can run them before downloading GuitarSet or training the model. Install Chromium once for the Playwright interaction tests.

```sh
uv run --no-project --python 3.12 --with playwright playwright install chromium --only-shell
uv run --no-project --python 3.12 --with playwright --with-requirements requirements.txt python -m unittest discover -s tests -v
```

To include the optional model training, export and WAV decoding tests, add `--with torch==2.16.0 --with scipy` before `python` in the test command.

## Offline studio

The neural model follows overlapping notes and measures pitch motion per string. The original melody models pick one pitch per attack. All three use standard tuning with 22 frets and number the high E string 1.

For a first listen, try the [study library](docs/library.md). Press **0** to borrow a vibrato from the next note and hear it on an actual guitar bend. **/** opens the other recordings and keeps your place in each one.

In [Two notes, four ways](docs/two-notes.md), press **0** for a blind listening round. Guess bend or slide, then compare the two recorded pitch curves. **R** switches between automatic and calibrated string estimates.

Press **,** to [read the whole tab](docs/sheet.md). **L** loops a bar, **Shift+]** extends it and **B** adds a metronome. **G** adjusts the beat grid. In the sheet, **Cmd+P** prints the tab or saves a PDF. **X** exports MusicXML for the selected guitar and **Shift+X** includes both parts of a duet.

Open a studio HTML file in a browser. Press **O** or drop a recording onto the page. Try **Space** to play and **3** to hear the detected notes with their pitch curves. Select a motion marker to loop it. Press **E** to adjust the fingering. Use **Cmd+S** to keep a copy of a take, **M** for MIDI, **T** for tab CSV or **C** for pitch CSV.

Press **.** to [move a note, change its fret or remove it](docs/note-editing.md). Press **+** to add a missed pick. Inside the editor, **P** previews the phrase and **R** plays the recording over the same interval. **Enter** applies the edit.

For one note at a time, press **G** to open [lead guitar mode](docs/lead.md). It follows bends and [pre-bent releases](docs/prebends.md), measures vibrato and tracks [slides across frets](docs/slides.md). Leave it off when strings ring together.

For a bend or vibrato against a second ringing string, press **U** for [double stops](docs/double-stops.md). When the studio finds a pair, press **Y** to loop it at half speed and **4** or **5** to hear each string of the rendered tab on its own. Use the default mode for chords.

To practice a bend, select the note and press **F**. Press **1** to hear the recording, **2** to hear the note at a fixed pitch, then **N** to play your version or **O** to open one. [Pitch practice](docs/practice.md) lines up the picks and shows where your pitch and timing differ. **Esc** returns to the tab.

Press **X** to [reshape a note or borrow a vibrato](docs/pitch-transfer.md). In the editor, **C** copies the pitch, **J** or **K** picks a destination, and **V** tries the copy. Press **A** to layer a measured vibrato over an existing bend. Compare **1** and **2** before applying with **Enter**.

On an isolated lead guitar, press **Z** to [hear the edits on your recording](docs/pitch-transfer.md#retune-the-recorded-guitar). Compare **1** for the original, **2** to hear the fretted pitches straight and **3** to hear your edits. **W** writes a new WAV. The original stays available.

In a [sampled guitar studio](docs/electric.md), press **H** to hear the selected fret and **E** to move it to another string. **Q** switches the playback instrument. **W** exports a WAV of the tab. Lead replay follows the recorded dynamics and the MIDI file includes the estimated picking strength.

To play into the studio, press **N**, then **Space** to request microphone or interface access. The tuner shows the nearest note and its deviation in cents. The studio records mono without playing the input through the speakers. Press **Space** to stop and release the input. Listen back, press **W** to save the unprocessed PCM WAV, **T** to transcribe or **N** to start over. **Esc** during recording discards the take. A browser that blocks local microphone access can still open a recording with **O**.

For more accurate string choices, record the six open strings separately in one take. Start at low E, let each ring for a second, and mute it before the next. Press **I** to load that take, then **O** to transcribe a performance on the same guitar. A saved copy keeps six measurements and leaves out the calibration audio. Press **I** again to clear or replace the profile. Calibration affects future imports. See [how to measure a guitar](docs/calibration.md) for the CLI and evaluation.

Transcription runs in a local worker. A 16-bit PCM WAV follows the Python resampling path. Other codecs, including MP3 and M4A, depend on the browser's audio decoder. A saved copy contains the model and audio, including the other part if you save a paired example. Opening your own recording replaces the current piece in a single-piece studio. The library keeps both in memory. Keep the copy private if the recording is private.

When you [build the studio](#train-the-model-and-build-the-studio), the optional `wasmtime` package compiles a small WebAssembly routine. The player also works in plain JavaScript.

The GuitarSet studio pairs the solo and rhythm recordings. Press **R** to switch the part on the fretboard and **V** to play both in sync. Press **4** to mute the part you are reading and play it yourself. The loop and playback speed carry over when switching parts. In *Rock in C#*, try the rise at 2.6 seconds and the vibrato near 30.3 seconds. The model's estimates can vary between training runs.

For a single recording, replace the GuitarSet and title options with your WAV path. A studio copy includes the neural weights, so you can open more recordings offline. The raw dataset and fitted weights are excluded from Git.

## Reproduce the benchmark

After [downloading GuitarSet](#download-guitarset), run the original melody benchmark to fit the string classifier.

```sh
uv run --no-project --python 3.12 --with-requirements requirements.txt python -m fretline.benchmark
```

The benchmark writes `runs/strings.npy` and compares acoustic, hand-only and combined fingering on the same events. The hand search runs locally in Fretline. It replaces the old `--urdr-tab` option. Use `--acoustic-weight 0.5` to try a smaller contribution from the classifier or `--acoustic-weight 0` to reproduce the hand-only result.

## Transcribe a recording

Use a 16-bit PCM WAV at 16 kHz or higher. Multichannel files are averaged to mono. Run the benchmark once to fit the string model, then run the following command from the repository root.

```sh
uv run --no-project --python 3.12 --with-requirements requirements.txt python -m fretline my-solo.wav > runs/tab.csv
```

## Play chords and follow individual strings

The neural model trains on both parts of each recording, 120 solos and 120 accompaniments from players 00 through 03. Training uses PyTorch. It exports weights to `runs/neural.npz` and checks the NumPy predictions against PyTorch. Use `--device mps` on Apple Silicon, `--device cuda` on an NVIDIA GPU, or omit the device for CPU training.

```sh
uv run --no-project --python 3.12 --with torch==2.16.0 --with numpy python -m fretline.neural_benchmark --train --device mps --pitch
uv run --no-project --python 3.12 --with numpy python -m fretline my-guitar.wav --neural-model runs/neural.npz > runs/notes.csv
uv run --no-project --python 3.12 --with numpy python -m fretline my-guitar.wav --neural-model runs/neural.npz --pitch > runs/strings.csv
uv run --no-project --python 3.12 --with numpy python -m fretline.player --guitarset 04_BN3-119-G --comp --neural-model runs/neural.npz --output runs/rhythm.html
```

The note CSV adds `end_s`. With `--pitch` each ringing string gets a row every 10 ms. Missing measurements leave Hz and cents blank. Remove `--comp` to try the corresponding solo. Use a WAV path in place of the GuitarSet arguments for your own audio.

The network sees short and long spectra every 20 ms. It checks the fundamental and its overtones for 47 candidate pitches. Separate outputs estimate attacks, sustained notes and the six strings. The decoder assigns distinct strings to notes attacked within 20 ms of the first note in a group. If no playable shape exists, stronger attacks take priority. The [hand search](docs/ringing-strings.md) favors free strings when a previous note is still ringing. Reusing a string ends its previous note.

During a gradual rise, the pitch can leave its original semitone before the string stops ringing. Fretline follows a continuous dominant voice through these cases. In chords it [checks for shared overtones](docs/chord-pitch.md) and tracks each ringing string at its own tuning. Unisons, fast slides and wide bends in chords remain difficult. Pitch motion cannot establish the technique a guitarist used.

### Neural development results

The [temporal model](docs/temporal.md) uses a longer stretch of audio to decide when each string starts and stops. An [ensemble with an extended model](docs/extended.md) matched 149 more rhythm notes including their end times on player 04 with automatic string estimates. The CLI and offline studio also accept either model on its own. The results below use the original compact model.

For electric guitar, the [training and pickup comparison](docs/electric-training.md) covers higher frets using recorded plucks from two guitars. The evaluation scores a separate guitarist through an amplifier and a direct connection.

You can [bundle profiles from several guitars](docs/calibration.md#estimate-strings-without-a-setup-recording) so the studio estimates the string from overtones in a new recording. On the amp recordings this raised tab F1 from 53.53% to 59.14%. A profile you load with **I** takes priority.

In the [upper fret study](docs/electric-training.md#hear-both-transcriptions), press **R** to compare the compact and electric tabs at the same point in a song. The fretboard shows where the MIDI pickup disagrees.

These are pooled microphone results on player 04, used for model selection. Adding an end check requires the release to fall within 50 ms or 20% of the reference duration, whichever is larger, using the same onset matches.

| Part | Reference | Predicted | Note F1 | Tab F1 | Note F1 with end | Tab F1 with end |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 30 solos | 2,584 | 2,511 | 88.36% | 81.84% | 79.69% | 74.03% |
| 30 rhythm parts | 7,669 | 7,726 | 77.99% | 72.17% | 55.51% | 51.45% |

With a string profile measured on the training players, solo tab F1 reached **88.05%** and rhythm tab F1 reached **75.97%**. The [calibration experiment](docs/calibration.md) includes a separate check on acoustic and electric guitars.

For overlapping notes, count each annotated string once per 10 ms frame with at least two strings sounding. On rhythm guitar, holding the detected fret pitch matched 64,271 of 216,846 such frames within 10 cents (29.64%). Following the individual curves matched 129,423 (59.68%). These are recall figures. Missing strings count as misses. The benchmark also reports frame F1 including extra predictions, with a match requiring the correct string.

Run `python -m fretline.neural_benchmark --pitch` in the NumPy environment to score saved weights. For a different split, train with `--player 03 --model runs/neural-without-03.npz` to exclude 03 from fitting. The benchmark checks the saved training players before scoring. Device and library differences can affect training. Player 05 stays reserved.

## Rescore attacks with the pitch curve

The optional phrase model uses the continuous pitch estimates before and after each candidate attack. The first forest decides which pitch to keep, if any. It sees the original pitch and alternatives from the following 20 to 90 ms. The second forest scores strings from the harmonic features. The hand search uses these probabilities with a weight of 0.75.

Train once using scikit-learn, then evaluate or transcribe using NumPy alone. The training command writes the decision trees as arrays in `runs/phrase.npz`. It checks the exported predictions against scikit-learn before saving.

```sh
uv run --no-project --python 3.12 --with scikit-learn==1.10.0 python -m fretline.phrase_benchmark --train
uv run --no-project --python 3.12 --with-requirements requirements.txt python -m fretline.phrase_benchmark
uv run --no-project --python 3.12 --with-requirements requirements.txt python -m fretline my-solo.wav --phrase-model runs/phrase.npz > runs/phrase.csv
```

Add `--pitch` for a curve relative to the revised notes. The model expects the full set of candidate attacks so it cannot be combined with `--suppress-retriggers`.

| Player 04, 2,584 reference notes | Predicted | Pitch matches | Tab matches | Note F1 | Tab F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ridge and hand search | 3,978 | 2,148 | 1,400 | 65.47% | 42.67% |
| Phrase model and hand search | 2,285 | 2,061 | 1,709 | 84.66% | 70.20% |

The model drops 87 pitch matches while removing 1,606 unmatched predictions. It recovers 309 more correct tabs. Both classifiers used only players 00 through 03 for fitting. We compared classifier families, tree settings, acceptance thresholds and movement weights on player 04. Treat these numbers as development results. The detector can still miss quiet notes, merge legato passages and assign a plausible alternative string.

## Practice player

After fitting the phrase model, export a self-contained HTML file. Open it in a browser. The file embeds the recording, so keep it private if the original audio is private. Each command expects a new output path.

```sh
uv run --no-project --python 3.12 --with-requirements requirements.txt python -m fretline.player my-solo.wav --output runs/solo.html
uv run --no-project --python 3.12 --with-requirements requirements.txt python -m fretline.player --guitarset 04_BN3-119-G --title "Bossa nova in G" --output runs/bossa.html
```

Try the last vibrato marker in the GuitarSet example. It loops the phrase near 30 seconds and switches the plot to cents relative to the detected note. Compare the recording with fixed-pitch tab and tab with pitch motion. Both synthesized takes use the same pluck sound. The latter follows measured pitch up to four semitones from each note, or an octave on a slide.

| Key | Action |
| --- | --- |
| Space, J, K | Play or pause, previous note, next note |
| Left, Right, Home, End | Seek by one second or jump to either end |
| 1, 2, 3 | Recording, tab, tab with pitch motion |
| A, B, L | Set loop start, set end and repeat, toggle loop |
| S, P | Cycle playback speed, toggle pitch and cents |
| D | Jump to the next disagreement in a GuitarSet recording |
| O, Cmd+O | Open audio in a studio file |
| G | Open a lead guitar recording or toggle lead mode in the recorder |
| N, then Space | Open the recorder, start or stop a take |
| I, then N | Record the open strings for calibration |
| W, T, N in recording review | Save the WAV, use the take, retake |
| R | Switch between parts or between two tabs of the same performance |
| V, 4 | Play both parts or hear only the other guitar in a two-part recording |
| E, then 1 through 6 | Choose a playable string for the current pitch |
| . and + | Edit the current note or insert a new one in a neural player |
| , | Open the tab sheet and beat grid |
| Cmd+Z, Cmd+Shift+Z | Undo or redo an edit |
| Cmd+S | Download a new player with the current tab |
| M, T, C | Save MIDI, tab CSV or neural pitch CSV |
| Cmd+K, Ctrl+K, ? | Search commands and pitch motion markers |
| Esc | Close commands or stop and clear the loop |

Use E to pause and edit a note. Click an outlined fret or choose its string by number. J and K move between notes while editing. Play or Esc leaves the editor. Ctrl also works in place of Cmd. Save copy embeds the changes and recording in a new HTML file. The original stays untouched. The CSV includes your new positions. MIDI keeps the same pitches and timing.

Click a fret number in the scrolling tab to select one note of a chord. J and K visit every note even at a shared attack time. A choice marked “swap” moves a second note to the first string. Choices that would leave two notes ringing on the same string are disabled. Undo reverses both changes. Neural exports use one MIDI channel per string so pitch bends and releases stay independent.

The mint marker shows the current fingering. In GuitarSet mode an amber ring marks a different annotated position for the same pitch. The player pairs each detected note with the earliest unused annotation at that pitch within 50 ms. This comparison starts from predictions, so missed notes have no marker. Reference annotations never enter the decoder.

Pitch motion markers are listening suggestions. A rise may be a slide or a tracking error. A repeated oscillation may be vibrato. Neither is a verified technique label. MIDI uses an octave on strings with slides and four semitones on the other strings. The phrase model sustains each note to the following attack or the end of the file. Neural playback uses estimated releases.

## Continuous pitch

```sh
uv run --no-project --python 3.12 --with-requirements requirements.txt python -m fretline my-solo.wav --pitch > runs/pitch.csv
uv run --no-project --python 3.12 --with-requirements requirements.txt python -m fretline.pitch_benchmark
```

The curve has one row roughly every 10 ms. A 40 ms window centered at each timestamp gives a normalized autocorrelation. The tracker interpolates peaks between samples, favors candidates near the latest detected note and chooses the shortest strong period. It estimates one voice at a time. Periodicity measures waveform similarity from 0 to 1. Rejected frames have zero periodicity or very low energy and leave frequency and cents blank.

The note columns identify the latest attack, even during rests. They stay blank before the first detection. The signed offset is relative to that attack's MIDI pitch. A rise of 200 cents is a whole step. A spurious detection can change the reference mid-bend. Try `--pitch --suppress-retriggers` for a second pass.

On player 04, 61,383 frames had one string annotated within 3 ms. We excluded 2,835 overlapping and 27,197 unannotated frames. The tracker returned frequency on 98.64% of scored frames with a median absolute error of 3.45 cents on those estimates. Missing estimates count as misses in both columns below.

| Player 04 development method | Within 10 cents | Within 50 cents |
| --- | ---: | ---: |
| Hold the most recent detected MIDI pitch | 49.09% | 85.13% |
| Track continuous pitch | 76.50% | 89.35% |

The thresholds were tuned on this player. These figures measure pitch during annotated notes. They do not measure silence detection or tab accuracy.

## Evaluation design

- Fit the string classifier on the 120 solo tracks from players 00 through 03. Use player 04 for development. Reserve player 05 for a later test with frozen settings. These splits separate players. The musical material can repeat.
- Detect attacks with spectral flux at 10 ms intervals. Score candidate pitches against eight harmonics in a 90 ms window. A ridge classifier uses pitch and relative harmonic amplitudes over 120 ms. It masks strings that cannot play the pitch.
- Measure end-to-end note F1 with exact rounded MIDI and a 50 ms onset tolerance. Tab F1 also requires the correct string, which fixes the fret. Count matches one to one within each recording and pool counts across recordings. Durations are outside this metric.
- Separately supply the annotated pitch and onset to test fingering in isolation. Compare the lowest playable fret, a pitch-only ridge model, the acoustic model, hand position alone and the combined search.

## Choosing a fingering

Each hand position covers four consecutive frets. For every note and position, Fretline chooses the playable string with the lowest reach cost minus twice its acoustic score. A fret in reach costs zero, a one-fret stretch costs 1, and an open string costs 1.5. More distant frets cost 2.5 plus a small distance penalty so one pitch error has limited influence on the surrounding phrase. A Viterbi search charges 1 per fret of hand movement and adds a small preference for lower positions. The search starts fresh for each recording.

The detector still emits one pitch per attack, so it misses simultaneous notes. A note can also change pitch while the hand stays in place. Try `--suppress-retriggers` with either command to filter extra attacks during bends and vibrato. For candidates within two semitones of the previous note, the filter checks whether the waveform stays periodic across the attack without a clear rise in energy. It keeps the first pitch estimate. It can miss soft repeated notes.

The CSV still infers fret from rounded pitch and string. A pre-bent note can therefore produce the wrong fret. The pitch curve captures the motion of the sounding note. Inferring the physical fret of a pre-bend remains an open problem. GuitarSet provides per-string pitch contours but no explicit technique labels in these recordings.

## Development results

Player 04 has 2,584 reference notes across 30 solos. With the original detector, 2,148 of 3,978 candidates matched pitch and onset (65.47% note F1). Each row uses those same candidates for tab F1. The last column supplies the correct pitch and onset separately.

| Fingering | Tab matches | Tab F1 | String accuracy with reference notes |
| --- | ---: | ---: | ---: |
| Acoustic | 1,212 | 36.94% | 54.72% |
| Hand position | 1,278 | 38.95% | 67.26% |
| Combined, weight 0.5 | 1,322 | 40.29% | 73.65% |
| Combined, weight 2 (default) | 1,400 | 42.67% | 68.89% |

With reference notes, the lowest fret reached 35.76% and pitch alone reached 49.57%. The hand-only search reproduced the choices of Urdr at `c1cf4a4` on both the reference and detected notes for this player.

We selected weight 2 for end-to-end tab F1 on player 04 after trying several weights. The smaller weight did better with reference notes. The default beat acoustic fingering on 21 of the 30 recordings and lost on nine.

With `--suppress-retriggers`, the default search produced 3,135 candidates, 2,030 pitch matches and 1,288 tab matches (70.99% note F1 and 45.04% tab F1). Filtering reduced false positives but lost 118 pitch matches and 112 tab matches, so it remains optional. These scores measure transcription only.

All reported results are development measurements. Player 05 remains reserved for evaluation after settings are frozen.

## Dataset credits

[GuitarSet v1.1.0](https://zenodo.org/records/3371780) by Qingyang Xi, Rachel M. Bittner, Johan Pauwels, Xuzhou Ye and Juan P. Bello (Zenodo, 2019) is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The GIF shows Fretline's transcription of the solo and rhythm recordings from `04_Rock1-90-C#`.

Fretline uses [IDMT-SMT-GUITAR](https://doi.org/10.5281/zenodo.7544110) only for [evaluation](docs/idmt.md). The dataset is licensed under [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/). No IDMT audio is distributed with this repository.

## License

Fretline Transcription is released under the [MIT License](LICENSE).
