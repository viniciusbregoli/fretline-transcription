# Transcribing an electric guitar

GuitarSet has 43,508 eligible notes across the 240 training performances by players 00 through 03. Only 1,278 start at fret 12 or above. A model can identify the pitch in a high solo and still put an entire phrase one string away.

The electric training option creates 88 additional performances. It takes the playing times and fingerings from a shuffled subset of the training annotations, changes the tempo, and moves groups of notes up or down the neck. Each four-second group gets a common shift that keeps every fret between 0 and 22. A chord within the group keeps its shape.

Each performance uses one of four sources, the amplifier or direct signal of guitarist P1 or P2 from [Guitar-TECHS](https://zenodo.org/records/14963133). Fretline plays the recorded sample at the new position. It varies volume and damping, sometimes applies saturation, and stops each string at the next pick on that string. Labels follow the rendered audio. This added 16,145 notes, including 7,780 at or above fret 12.

These are synthetic mixtures of recorded plucks. There are no recorded transitions between the frets. The mixtures teach the model about the sound of different positions and do not provide labels for bends or slides.

## Train and evaluate

Keep the [GuitarSet](https://zenodo.org/records/3371780) archives in `data` as described in the README. Download `P1_singlenotes.zip` and `P2_singlenotes.zip` to `data/techs` for training. Evaluation on electric performances only needs `P3_music.zip` in the same directory. Leave the archives zipped.

```sh
uv run --no-project --python 3.12 --with torch --with numpy --with scipy python -m fretline.neural_benchmark --train --architecture temporal --device mps --steps 5400 --electric data/techs --model runs/temporal-electric.npz
for model in runs/temporal.npz runs/temporal-electric.npz
do
  uv run --no-project --python 3.12 --with numpy --with mido --with scipy python -m fretline.electric_benchmark --model "$model"
done
```

Use the [temporal training commands](temporal.md) for the acoustic model. Both runs use 5,400 steps. Adding the electric examples changes the proportion of acoustic performances in the sampled training crops. PyTorch and SciPy are unnecessary for transcribing your own WAV with the exported model.

## Interpreting the pickup scores

The [Guitar-TECHS paper](https://arxiv.org/pdf/2501.03720) describes the MIDI pickup used for the reference. The benchmark reads the P3 performances on six MIDI channels, with the first channel corresponding to high E. It counts a repeated note-on as the end of a previous pick of the same pitch on that channel. Events shorter than 40 ms and events with no end are excluded. The remaining 1,762 notes include four outside Fretline's standard tuning and 22-fret range.

Each row pools the same 12 pieces. Amplifier and direct signals are scored separately. Only the mono audio goes to the model. The string, pitch and timing in the MIDI file are used after transcription. Matching uses the same onset and end tolerances as [the acoustic benchmark](temporal.md).

These scores measure agreement with a pickup. It can trigger on string noise, miss a note or report it late. The reference gives no continuous target for a bend. We examined P3 to develop this experiment. We excluded P3 from training and kept GuitarSet player 05 reserved.

| Input and temporal training data | Predictions | Pitch matches | Tab matches | Note F1 | Tab F1 | Tab F1 with end |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Amp, acoustic | 1,098 | 1,024 | 592 | 71.61% | 41.40% | 35.17% |
| Amp, mixed | 1,410 | 1,216 | 849 | 76.67% | 53.53% | 44.96% |
| Direct, acoustic | 1,247 | 1,114 | 637 | 74.04% | 42.34% | 35.43% |
| Direct, mixed | 1,446 | 1,234 | 820 | 76.93% | 51.12% | 40.96% |

Both models chose the strings without a profile. The mixed model found 257 additional matches on the amp recordings and 183 on the direct input. These totals count the exact string and fret with a matching onset.

### Positions from fret 12 through 22

There were 468 reference notes in this range. The high-fret counts below include only the playable range. The table above retains the four out-of-range pickup events in its denominator.

| Signal | Acoustic predictions | Acoustic matches | Mixed predictions | Mixed matches |
| --- | ---: | ---: | ---: | ---: |
| Amp | 82 | 45 | 435 | 244 |
| Direct | 139 | 77 | 404 | 239 |

All 94 pickup notes in piece 09 are on the upper neck. With the amp recording, acoustic training matched 62 pitches and placed 10 on the right string. The mixed model matched 87 pitches and placed 61 on the right string. This is a selected example that motivated the training change.

### Choosing weights

The electric training run is optional. On the GuitarSet player 04 microphone recordings, the six-string calibration was the same for both models. The mixed model made more predictions and missed more releases.

| Part | Acoustic tab F1 | Mixed tab F1 | Acoustic with end | Mixed with end |
| --- | ---: | ---: | ---: | ---: |
| Solo | 89.11% | 88.36% | 82.36% | 81.51% |
| Rhythm | 79.40% | 79.38% | 61.89% | 60.62% |

Start with `runs/temporal.npz` for an acoustic recording. For an electric take, try `--neural-model runs/temporal-electric.npz` in the [offline studio](../README.md#offline-studio). Avoid using an acoustic guitar profile for a different instrument.

## Hear both transcriptions

Build the original compact network and the [electric model with string estimates](calibration.md#estimate-strings-without-a-setup-recording). To hear the tone of individual strings, add the [recorded guitar](electric.md) with `--samples runs/electric.npz`.

```sh
uv run --no-project --python 3.12 --with numpy --with scipy --with mido --with wasmtime python -m fretline.electric_study --output runs/high-frets.html
```

Open the file and press **R** to switch tabs while the same recording plays. **2** plays the fretted pitches and **3** follows each note's measured pitch. **1** returns to the amplifier recording. Loops stay in place. Each tab keeps its own edits. **D** jumps to a prediction with a different pickup position or no matching pitch. **Cmd+S** saves both tabs, and the MIDI and WAV buttons export the active one. Imported recordings use the electric model.

The first E3 in piece 09 illustrates what changed. The compact network picked fret 7 on the A string. The electric network picked fret 12 on the low E string, which agrees with the pickup. Try **H**, **R**, **H** with the sampled guitar to hear both positions.

On our fitted models, the compact tab agreed with the pickup string on 0 of 57 pitch matches. The electric tab agreed on 64 of 87. The counter pairs each prediction with the earliest unused pickup note of the same pitch within 50 ms. It updates when you edit the tab. It excludes missed pitches, so use the full benchmark for F1. The pickup can also make mistakes.

The effect varies between pieces. In the separate benchmark above, the mixed model with and without string estimates matched 146 pitches on the direct input of piece 01. Automatic estimates reduced string matches from 102 to 80 there.
