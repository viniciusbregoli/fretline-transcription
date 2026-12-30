# Fretline Transcription

Turn a guitar recording into a CSV of onset, MIDI pitch, string and fret. The baseline picks one pitch per attack, then uses the sound of the note to choose among possible strings. Standard tuning, 22 frets, string 1 is high E.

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

The benchmark writes `runs/strings.npy`. To include the hand-position baseline, append `--urdr-tab ../urdr/engine/tab.py` to the benchmark command. This executes the supplied Python file and calls its `assign_frets` function. Only use a trusted checkout.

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
- Separately supply the annotated pitch and onset to test fingering in isolation. Compare the lowest playable fret, a pitch-only ridge model and the full model. The optional Urdr comparison uses the complete annotated pitch sequence.

A solo track can include overlapping notes. This detector emits one pitch per attack, so it misses simultaneous notes. Each predicted position is individually playable. The model does not yet plan transitions between frets.
