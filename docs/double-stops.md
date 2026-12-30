# Bending into unison

At 9.66 s in guitarist P3's piece 11 from [Guitar-TECHS](https://zenodo.org/records/14963133), Fretline estimates an open high E and a D at the third fret on the B string. The D rises by about 194 cents. The two notes end up sounding at nearly the same frequency. Both the amplifier and direct recordings give this result.

## Hear the two readings

Start with `P3_music.zip` in `data/techs`, the [electric model](electric-training.md) with [string profiles](calibration.md), and the [sampled guitar](electric.md).

```sh
uv run --no-project --python 3.12 --with numpy --with scipy --with mido --with wasmtime python -m fretline.electric_study --piece 11 --double-stops --samples runs/electric.npz --output runs/unison.html
```

Open the file and press **Space**. The loop starts at half speed. Try **1** for the recording, **2** for fixed pitches and **3** for the moving pitches. Switch between the standard and double stop readings with **R**. **4** and **5** play one string of the rendered tab at a time. **3** brings the two strings back together. **W** exports the selected rendering at full speed, including the rest of the piece. The parts are played from the inferred notes and curves. They are not isolated microphone tracks.

The MIDI pickup reports D, D sharp and E in sequence on the second string. It gives a useful check on where the notes start. Its discrete events cannot verify the continuous curve or distinguish a bend from a slide. Fretline reads the audio before loading those events.

## Use another take

Press **U** to open a file, or select double stops in the recorder. For the strongest detected pair, **Y** selects the loop and **P** changes the vertical scale between absolute pitch and cents relative to each fret. **Esc** pauses and clears the loop. For a WAV on disk, use the same decoder in Python.

```sh
uv run --no-project --python 3.12 --with numpy python -m fretline phrase.wav --neural-model runs/auto-electric.npz --double-stops --pitch > runs/curves.csv
uv run --no-project --python 3.12 --with numpy --with wasmtime python -m fretline.player phrase.wav --neural-model runs/auto-electric.npz --double-stops --studio --samples runs/electric.npz --output runs/pair.html
```

The optional decoder looks for two sustained picks on distinct strings. It follows six harmonics on a 5 cent grid every 10 ms, allows up to 20 cents of movement per step and checks for energy specific to each note. An apparent pick during a glide can belong to the existing note. A new attack or a new chord can end the path. A local fit of two oscillators per partial uses phase drift to refine each pitch. A shared partial carries little information about the individual pitches at exact unison.

The search assumes one string is nearly stationary. It needs at least half a second for a rising bend and scans at most 4.5 seconds. It can miss short bends, combine separate picks or mistake a slide for a bend. Use the standard decoder for strumming and [lead mode](lead.md) for a single moving voice.

## What the measurements cover

The commands compare the two decoders on identical waveforms with the same model. The first two use generated plucks. The last mixes recorded notes and also needs `P1_singlenotes.zip`, `P2_singlenotes.zip`, `P1_techniques.zip`, `P2_techniques.zip` and the compact model `runs/neural.npz`.

```sh
uv run --no-project --python 3.12 --with numpy python -m fretline.double_stop_benchmark
uv run --no-project --python 3.12 --with numpy python -m fretline.double_stop_benchmark --seed 817025
uv run --no-project --python 3.12 --with numpy --with scipy python -m fretline.double_stop_benchmark --techs data/techs
```

Each generated set includes 72 bends and 48 controls. The second set changes random pluck properties and relative levels while repeating the same exercises. A match requires the right starting pitch within 50 ms. Follow the string assigned to that attack, leaving out 50 ms at either end of the reference. A missed attack or early release costs pitch frames. The mixtures do not establish string accuracy. Percentages below count frames within 10 cents on the 72 bends.

| Set | Decoder | Bend marked | Exactly two matching notes | Moving pitch | Held pitch |
| --- | --- | ---: | ---: | ---: | ---: |
| Development | Standard | 9 | 56 | 21.26% | 51.57% |
| Development | Double stops | 72 | 72 | 99.12% | 96.59% |
| Second render | Standard | 8 | 52 | 19.15% | 45.06% |
| Second render | Double stops | 70 | 69 | 95.91% | 95.11% |

Neither decoder marked a bend in the controls. The double stop decoder marked vibrato on a held string twice in the development set and three times in the second render, including controls.

For the recordings, the compact lead model first selects isolated examples with a bend or vibrato and a measurable pitch. A different string from the same player's chromatic scale is mixed in. The electric model has used these players' single notes during training. These are development examples with estimated references. The results measure how often a marker survives the mix. They do not measure sensitivity to hand-labeled gestures on a live performance.

| Isolated examples mixed with a second string | Clips | Standard | Double stops |
| --- | ---: | ---: | ---: |
| P1 amp and P2 direct, bend marked | 69 | 3 | 41 |
| P1 direct, vibrato marked | 112 | 8 | 96 |

On those 69 bend clips, agreement with the isolated pitch within 10 cents rose from 15.00% to 60.28% for the moving note and from 59.95% to 83.89% for the held note. This check skips missing reference frames. Both decoders matched 130 of the 138 starting pitches.
