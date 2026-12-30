# Fretline Transcription

Turn a guitar recording into a CSV of onset, MIDI pitch, string and fret. Fretline picks one pitch per attack, then chooses strings for the whole recording using both the sound of each note and the movement of the fretting hand. Standard tuning, 22 frets, string 1 is high E.

## Reproduce the benchmark

Use Python 3.12 and uv. Download the two original archives from [GuitarSet v1.1.0](https://zenodo.org/records/3371780) into `data/`. Leave them zipped. The experiment reads the microphone recordings, with the separate string annotations used for training and scoring.

```sh
mkdir -p data
for file in annotation.zip audio_mono-mic.zip
do
  curl -fL --retry 3 -C - "https://zenodo.org/records/3371780/files/$file?download=1" -o "data/$file"
done
uv run --no-project --python 3.12 --with-requirements requirements.txt python -m fretline.benchmark
```

The benchmark writes `runs/strings.npy` and compares acoustic, hand-only and combined fingering on the same events. The hand search runs locally in Fretline. It replaces the old `--urdr-tab` option. Use `--acoustic-weight 0.5` to try a smaller contribution from the classifier or `--acoustic-weight 0` to reproduce the hand-only result.

## Transcribe a recording

Use a 16-bit PCM WAV at 16 kHz or higher. Multichannel files are averaged to mono. Run the benchmark once to fit the string model, then run the following commands from the repository root.

```sh
uv run --no-project --python 3.12 --with-requirements requirements.txt python -m fretline my-solo.wav > runs/tab.csv
uv run --no-project --python 3.12 --with-requirements requirements.txt python -m unittest discover -s tests -v
```

The tests use short synthetic signals and an in-memory recording written into temporary archives. They can run before downloading GuitarSet.

## Evaluation design

- Fit the string classifier on the 120 solo tracks from players 00 through 03. Use player 04 for development. Reserve player 05 for a later test with frozen settings. These splits separate players. The musical material can repeat.
- Detect attacks with spectral flux at 10 ms intervals. Score candidate pitches against eight harmonics in a 90 ms window. A ridge classifier uses pitch and relative harmonic amplitudes over 120 ms. It masks strings that cannot play the pitch.
- Measure end-to-end note F1 with exact rounded MIDI and a 50 ms onset tolerance. Tab F1 also requires the correct string, which fixes the fret. Count matches one to one within each recording and pool counts across recordings. Durations are outside this metric.
- Separately supply the annotated pitch and onset to test fingering in isolation. Compare the lowest playable fret, a pitch-only ridge model, the acoustic model, hand position alone and the combined search.

## Choosing a fingering

Each hand position covers four consecutive frets. For every note and position, Fretline chooses the playable string with the lowest reach cost minus twice its acoustic score. A fret in reach costs zero, a one-fret stretch costs 1, and an open string costs 1.5. More distant frets cost 2.5 plus a small distance penalty so one pitch error has limited influence on the surrounding phrase. A Viterbi search charges 1 per fret of hand movement and adds a small preference for lower positions. The search starts fresh for each recording.

The detector still emits one pitch per attack, so it misses simultaneous notes. A note can also change pitch while the hand stays in place. Try `--suppress-retriggers` with either command to filter extra attacks during bends and vibrato. For candidates within two semitones of the previous note, the filter checks whether the waveform stays periodic across the attack without a clear rise in energy. It keeps the first pitch estimate. It can miss soft repeated notes.

The CSV still infers fret from rounded pitch and string. A pre-bent note can therefore produce the wrong fret. Recovering the physical fret and describing a bend or vibrato will require tracking pitch over the note. GuitarSet provides per-string pitch contours but no explicit technique labels in these recordings.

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
