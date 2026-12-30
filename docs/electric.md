# Hear the fingering

The optional electric guitar uses a separate recording for every string and fret. The studio keeps the samples in its HTML file, so the instrument remains available when you open a new recording or save a copy.

1. Press **1**, **2** or **3** to switch between the original recording, straight tab and tab with pitch movement. **Space** plays or pauses. Both tab modes use the same guitar and volume envelope.
2. Press **E** to edit a note, then **H** to hear that fret in isolation. Pick another playable string with **1** through **6** and press **H** again. The pitch stays fixed while the tone changes. **Cmd+Z** undoes the edit. **Esc** leaves the editor.
3. **Q** switches between the sampled guitar and the oscillator. **W** saves a mono 22,050 Hz WAV of the selected tab part. It includes pitch movement unless straight tab is selected. The export uses the original speed and excludes the backing track. **M** saves MIDI. **W** in the microphone review still saves the raw recording.

## Build the instrument

Download `P1_singlenotes.zip` from [Guitar-TECHS](https://zenodo.org/records/14963133) into `data/techs`. Keep the archive zipped. The instrument only needs this file. For the five-note study, also download `P1_techniques.zip` and `P2_techniques.zip`. The study and studio require a [trained model](../README.md#play-chords-and-follow-individual-strings).

```sh
uv run --no-project --python 3.12 --with numpy --with scipy python -m fretline.samples
uv run --no-project --python 3.12 --with numpy --with scipy --with wasmtime python -m fretline.study --samples runs/electric.npz
uv run --no-project --python 3.12 --with numpy --with wasmtime python -m fretline.player solo.wav --lead --studio --samples runs/electric.npz --output runs/solo.html
```

The first command builds `runs/electric.npz` from the P1 amplifier microphone. Use `--guitarist P2 --source directinput --output runs/direct.npz` with `P2_singlenotes.zip` for a different instrument. Generated files stay local. The builders refuse to overwrite existing outputs.

The second command builds `runs/study.html` with five selected excerpts, including a bend that returns to the starting note and a slow periodic motion. The lead model transcribes each complete source before the program cuts and levels the excerpts. The selected times are in [study.py](../fretline/study.py). They illustrate what to listen for and cannot establish accuracy on new music.

## What the playback preserves

The sample builder looks for a pick near each four-second boundary of the chromatic run. It corrects the sample's tuning drift so the recorded performance can drive the pitch instead. The first 600 ms contain the real attack. A crossfade into one period of the sample's harmonics lets the note ring longer. The sustain is a repeating waveform and cannot reproduce all the noise or resonance of a played string.

In lead mode, the program measures RMS level every 10 ms in a 50 ms window confined to the note. It adjusts playback gain gradually to follow this envelope. The strongest level in the first 120 ms determines MIDI attack velocity relative to the loudest part of the performance. Velocity is an estimate, and MIDI instrument patches apply their own dynamics. For polyphonic recordings, the studio keeps the default attack velocity. Assigning the whole chord's level to every string would boost quiet voices.

The source recordings are from Guitar-TECHS by Hegel E. Pedroza Villalobos, Termeh Taheri, Wallace Abreu, Ryan Corey and Iran R. Roman, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The sampled player and its rendered WAV include credits. Keep the attribution and a description of edits with any shared excerpts or sample renders, including after conversion to formats that discard metadata.
