# Calibrating a guitar

An E4 can be an open first string, the fifth fret on the second string or the ninth fret on the third. The upper partials of each string sit slightly above integer multiples of the fundamental. The spacing helps distinguish these positions, even when two strings are tuned a few cents apart.

## Make a profile

Record one WAV with the open strings in standard tuning. Play low E, A, D, G, B, high E. Let each ring for about a second and mute it before the next pick. Use the same guitar and strings as the performance. Close microphones or a direct signal work well. If Fretline cannot measure a string, repeat the take with clear gaps between plucks.

Press **I** in the offline studio and choose the recording. Press **O** to import your performance. The existing transcription and its edits stay in place until you open another performance. **Cmd+S** saves the player with the measured profile. You can clear the calibration from the **I** dialog.

To use the CLI with an existing neural model, choose new output paths for profiles and players.

```sh
uv run --no-project --python 3.12 --with numpy python -m fretline.calibrate open-strings.wav --output runs/my-guitar.json
uv run --no-project --python 3.12 --with numpy python -m fretline take.wav --neural-model runs/neural.npz --profile runs/my-guitar.json > runs/take.csv
uv run --no-project --python 3.12 --with numpy python -m fretline.player take.wav --studio --profile runs/my-guitar.json --output runs/take.html
```

The CLI profile applies to the audio used to build the file. Imports start without an explicit calibration so a bundled example guitar cannot affect your recordings. Use **I** to set the profile for imports.

## Estimate strings without a setup recording

If you have several guitars on file, add their measurements to a copy of the model. For a new recording Fretline considers how well each set of strings explains the overtones across all the picks. **I** still takes priority. Clearing that calibration restores automatic estimates on the next import.

Supply `--profile` once per guitar, with at least two profiles. Alternatively, `--techs` measures the P1 and P2 chromatic runs in the [electric training archives](electric-training.md). The following command uses those two plus the GuitarSet profile measured below. The output stores the coefficients and training player IDs. It contains no recordings. Choose an unused output path.

```sh
uv run --no-project --python 3.12 --with numpy --with scipy python -m fretline.profiles --model runs/temporal-electric.npz --techs data/techs --profile runs/guitarset.json --output runs/auto-electric.npz
uv run --no-project --python 3.12 --with numpy --with scipy --with mido python -m fretline.electric_benchmark --model runs/auto-electric.npz
uv run --no-project --python 3.12 --with numpy --with wasmtime python -m fretline.player take.wav --studio --neural-model runs/auto-electric.npz --output runs/take-auto.html
```

For each guitar the decoder tries seven multiples of the measured coefficients, from about 0.71 to 1.41. Each pick votes for a scale by the best fit on a playable string. When one guitar wins consistently, the decoder gives it more weight across the whole take. When several guitars fit equally well, each pick can use its own best matches. This can change the string of the first note when you include the rest of the phrase.

On the same 12 P3 pieces, automatic estimates changed the string assignment without changing the number of matching pitches. A different string can also change a note's end time. The two signals capture the same performances and the reference comes from a MIDI pickup. We used these results while choosing how to combine the measurements.

| Input | Mixed model tab F1 | With estimates | Additional tab matches | With estimates and end check |
| --- | ---: | ---: | ---: | ---: |
| Amp | 53.53% | 59.14% | 89 | 48.55% |
| Direct | 51.12% | 59.48% | 134 | 46.88% |

The automatic estimates helped on ten of twelve pieces for each signal. Piece 01 lost three matches on the amp and 22 on the direct input. On GuitarSet player 04 the mixed model reached 88.36% tab F1 for solos and 79.02% for rhythm. The examples include a profile measured on training recordings from that same dataset.

For a check on other instruments, the [single-note benchmark](#other-guitars) below scores 72 fretted clips per source. Compare `--model runs/temporal-electric.npz` and `--model runs/auto-electric.npz` with the same split. The six open plucks are used only in the last column.

| Source | Split | Mixed model | With estimates | With six open strings |
| --- | --- | ---: | ---: | ---: |
| eqm | train | 56 | 65 | 66 |
| eqm2 | train | 47 | 61 | 68 |
| ele | train | 29 | 25 | 35 |
| ele_natural | validation | 24 | 36 | 49 |

On [198 IDMT phrases](idmt.md), six open notes per guitar raised tab F1 from 63.41% to 71.06%. The recording of the open strings was separate from each performance.

## Which string bent

In [lead mode](lead.md) the first 128 ms of a bend can cover several pitches. The overtones spread across the spectrum, making it hard to compare them to a steady open note. Fretline resamples the moving note at the fretted pitch for measurement. A rise in pitch at the same fret also increases tension. For a rise of `d` semitones the comparison scales the expected stretch by `2^(-d/6)`.

The check uses up to nine overlapping windows 40 ms apart. It needs at least two. With a measured profile it checks bends and vibrato. With a set of example instruments it checks bends only, using agreement across the whole line to weight each instrument. The previous fingering stays unless a fretted alternative scores more than 0.15 higher on a scale from zero to one. Among strings within 0.04 of the best score, the tracker takes the fret closest to its first choice. The pitch curve, pick and release stay unchanged.

On the 198 IDMT phrases the lead tracker matched 116 of 162 labeled bends at the right starting pitch within 50 ms. These are string matches among those 116 bends before and after the check, using the electric ensemble at `8eff633` and `db6215b`. These recordings informed the decision rule.

| Input | All 116 | Repeated D4 in Lick11, 80 | Other 36 | Tab F1 on all 63 phrases with motion labels |
| --- | ---: | ---: | ---: | ---: |
| Automatic | 91 to 111 | 65 to 80 | 26 to 31 | 65.65% to 67.30% |
| Six open notes | 81 to 113 | 51 to 79 | 30 to 34 | 71.26% to 73.98% |

The repeated D4 dominates the total. One common correction moved it from B-string fret 3 to G-string fret 7. A separate exercise illustrates the remaining ambiguity. On the seven detected bends in the G-string bending runs, automatic estimates still placed all seven on D. Six open notes gave the right string for all seven.

Run the [IDMT benchmark](idmt.md) twice and compare `phrases_lead.counts.bend_tabs` and `phrases_moving_lead.tab_f1`. For a separate check with the Guitar-TECHS P1 and P2 technique and chromatic archives, run the following command.

```sh
uv run --no-project --python 3.12 --with numpy --with scipy --with mido python -m fretline.electric_benchmark --bends --model runs/ensemble-electric.npz
```

The command reads the microphone and direct paths of each bending exercise. It compares a detected bend to a same-pitch pickup event within 50 ms. The two signal paths share the performance. A pickup can turn one bend into several MIDI notes, so this measures string agreement on matched picks only. The players' chromatic recordings also contributed to the electric model.

| Pickup matches | Automatic | Six open notes |
| --- | ---: | ---: |
| P1, 105 | 46 to 61 | 45 to 54 |
| P2, 38 | 26 to 30 | 27 to 31 |
| Both, 143 | 72 to 91 | 72 to 85 |

Of 172 markers, 29 had no matching pickup onset and pitch. Automatic mode gained 20 correct strings and lost one on the P1 direct path. Calibrated mode gained 13 with no losses. The six open notes came from the first two seconds of each open pluck on the same signal path.

## How it works

Fretline looks for the first 16 partials in a 128 ms window and interpolates peaks in the log spectrum. Subtracting the detuning of two partials cancels a common tuning offset. The model approximates that difference in cents as

```text
stretch[string] * (upper² - lower²) * 2^((MIDI - 64) / 6)
```

The profile stores six coefficients in high-to-low order. A weighted median of partial pairs estimates each coefficient, with less weight on noisy or crowded peaks. During transcription the decoder combines the fit to each string with the network's string scores and the cost of moving the hand. Calibration does not change the network's attack scores. A changed string can change when a previous note has to stop.

Profile estimates depend on the instrument. Effects, overlapping partials and rapid damping can obscure the spacing. A profile for someone else's strings can make a tab worse.

## GuitarSet

Use the microphone and annotation archives and the model from the [training instructions](../README.md#play-chords-and-follow-individual-strings). Measure the profile on annotated solo notes by players 00 through 03. The neural model uses both solos and rhythm parts.

```sh
uv run --no-project --python 3.12 --with numpy python -m fretline.calibrate --guitarset --output runs/guitarset.json
uv run --no-project --python 3.12 --with numpy python -m fretline.neural_benchmark --pitch --profile runs/guitarset.json
uv run --no-project --python 3.12 --with numpy --with wasmtime python -m fretline.player --studio --guitarset '04_Rock1-90-C#' --title 'Rock in C#' --profile runs/guitarset.json --output runs/rock-calibrated.html
```

Player 04 was used for model selection. The counts below pool 30 recordings per part. The end check requires the release within 50 ms or 20% of the annotated duration, whichever is larger.

| Part | Pitch matches | Tab matches before | Tab matches after | Tab F1 before | Tab F1 after | Tab F1 with end after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Solo | 2,251 | 2,085 | 2,243 | 81.84% | 88.05% | 79.88% |
| Rhythm | 6,003 | 5,555 | 5,848 | 72.17% | 75.97% | 54.63% |

On rhythm parts, 135,579 of 216,846 overlapping string frames matched the annotated pitch within 10 cents on the correct string (62.52%). Keeping each detected fret at its nominal pitch matched 67,363 (31.06%).

To evaluate another player, omit that player from both the neural model and the profile. For example, pair a model trained with `--player 03` with a profile fitted using `--exclude 03`. The benchmark rejects a profile or network that names the evaluation player in its training set. Player 05 remains reserved.

### Leave one player out

Each row uses the same fitted network for both columns. The network and profile see only the other three players from 00 through 03. These are development comparisons. We used the difficult cases to guide experiments. The pooled row sums matches and denominators across all four players before computing F1.

| Excluded player | Solo tab F1 | With profile | Rhythm tab F1 | With profile |
| --- | ---: | ---: | ---: | ---: |
| 00 | 74.66% | 85.58% | 66.93% | 74.86% |
| 01 | 76.52% | 89.76% | 81.50% | 83.55% |
| 02 | 76.08% | 89.78% | 68.52% | 75.55% |
| 03 | 58.60% | 90.14% | 71.03% | 80.86% |
| Pooled | 72.09% | 88.76% | 71.91% | 78.56% |

The 120 solos had 12,098 reference notes and 12,146 predictions. Exact tab matches rose from 8,739 to 10,759. The 120 rhythm parts had 31,410 reference notes and 29,180 predictions. Exact tab matches rose from 21,785 to 23,799. With the end check, calibrated tab F1 was 77.83% on solos and 57.54% on rhythm guitar.

```sh
for player in 00 01 02 03
do
  model="runs/neural-without-$player.npz"
  profile="runs/guitarset-without-$player.json"
  uv run --no-project --python 3.12 --with torch==2.16.0 --with numpy python -m fretline.neural_benchmark --train --device mps --pitch --player "$player" --model "$model"
  uv run --no-project --python 3.12 --with numpy python -m fretline.calibrate --guitarset --exclude "$player" --output "$profile"
  uv run --no-project --python 3.12 --with numpy python -m fretline.neural_benchmark --pitch --player "$player" --model "$model" --profile "$profile"
done
```

## Other guitars

The [Guitar Single-Note Recordings dataset](https://huggingface.co/datasets/collegefishiesd/guitar-fretboard-notes) provides recordings of each string at frets 0 through 12. The benchmark uses the six open recordings of each source for calibration. It scores the remaining 72 clips once each. Some clips repeat a pluck, so we use the strongest detected attack. A miss or wrong pitch earns no credit. These counts measure isolated positions. They do not measure timing or performance F1.

| Source | Split | Guitar | Correct pitches | Correct tabs before | Correct tabs after |
| --- | --- | --- | ---: | ---: | ---: |
| eqm | train | Acoustic | 72 | 54 | 66 |
| eqm2 | train | Acoustic | 71 | 47 | 68 |
| ele | train | Electric | 52 | 22 | 35 |
| ele_natural | validation | Electric | 60 | 31 | 44 |
| deb | test | Acoustic | 72 | 38 | 68 |

These are five recording sources from two players. The network weights came from GuitarSet. The first four sources informed the handling of weak fundamentals. We ran the test source after fixing the calibration and scoring rules. The large gap on electric guitar includes missed notes as well as string errors.

```sh
mkdir -p data/fretboard
rev=a33a26243e88e7ccd4893bee30eac3219ec8bef8
for split in train validation test
do
  file="$split-00000-of-00001.parquet"
  curl -fL --retry 3 "https://huggingface.co/datasets/collegefishiesd/guitar-fretboard-notes/resolve/$rev/data/$file" -o "data/fretboard/$file"
  uv run --no-project --python 3.12 --with numpy --with scipy --with pyarrow python -m fretline.fretboard_benchmark --split "$split"
done
```

Dataset credit goes to [collegefishiesd and the recording contributors](https://huggingface.co/datasets/collegefishiesd/guitar-fretboard-notes#contributors-and-recording-details), CC BY-SA 4.0. The recordings stay outside the repository.
