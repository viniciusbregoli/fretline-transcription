# Following individual strings in chords

A quiet A ringing below a louder A can appear to share the upper A's vibrato. Their overtones land close together. The tracker now makes two passes over each group of peaks. The first measures how far each string is from its fretted pitch. The second checks which peaks could also come from another string at that measured tuning. A shared peak gets less weight, even when it is the loudest one.

On a single string the tracker uses eight partials. In chords it uses six, since the higher partials are more likely to overlap. It works with a centered 80 ms Hann window and reports every 10 ms. A dominant voice moving beyond the search range on a solo string still takes priority. [Double stop paths](double-stops.md) also take priority, and [lead mode](lead.md) keeps its own tracker.

## Keep the movement

On steady notes, the tracker favors peaks near that string's usual tuning in this recording. It uses the median of at least 60 interior frames within 40 cents of the fret. With at least 50 such frames at the same fret, it uses that fret's median. Every new recording starts over. No calibration file or internet connection is needed.

A nine-frame median helps with the attack and the last few weak cycles of a note. It can also erase the peaks of a fast vibrato. The tracker keeps the unsmoothed measurement when successive pitch changes follow a smooth curve or when most of the partial energy agrees about a large excursion. The window stays within one pick. Gaps stay unvoiced.

## GuitarSet microphone results

Each row uses a [temporal network and guitar profile](temporal.md#leave-one-player-out) fitted without the named player. All 240 recordings here use the same guitar. The note and string assignments are identical in both columns. Pitch F1 requires the correct string and a pitch within ten cents at a 10 ms frame. Missing and extra predictions both count.

| Excluded player | Solo before | Solo after | Rhythm before | Rhythm after |
| --- | ---: | ---: | ---: | ---: |
| 00 | 77.49% | 79.94% | 64.59% | 68.14% |
| 01 | 68.81% | 69.72% | 68.90% | 70.95% |
| 02 | 77.56% | 78.73% | 63.93% | 67.61% |
| 03 | 76.13% | 76.40% | 70.29% | 73.65% |
| Pooled | 75.28% | 76.66% | 66.72% | 69.91% |

On rhythm guitar, the number of ten-cent matches rose on 117 recordings and fell on three. Of 899,613 reference frames with two or more strings sounding, matches went from 597,005 to 625,686. At the looser 50-cent threshold, pooled pitch F1 went from 82.59% to 82.70% for rhythm and 85.97% to 85.95% for solos.

Player 04 guided the choice of the tracker. On that player's 30 rhythm recordings the [ensemble](extended.md) with automatic string estimates went from 65.14% to 69.25% pitch F1 within ten cents. The number of matches during overlap went from 141,114 to 150,158 of 216,846. The 30 solos went from 75.58% to 76.23%. The browser and NumPy agreed on missing values and differed by at most 0.051 cents over 291,509 positions in those 60 recordings. Player 05 remains reserved.

## Given the picks

Here the tracker receives note boundaries, string assignments and nominal pitches. The score is the fraction of reference frames within ten cents, omitting 50 ms at each end. These tests isolate the pitch measurement. They cannot tell us how often the transcription finds a note.

The synthetic check makes 168 mixtures for each number of strings. The seven chord shapes vary in pitch and relative level. Each mixture starts with independent tuning offsets up to 20 cents. One string can rise by 35 cents or oscillate at 4, 5, 6 or 8 Hz. Some picks are delayed or saturated.

| Strings | Frames | Before | After | 8 Hz vibrato before | 8 Hz vibrato after |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 46,839 | 100.00% | 100.00% | 100.00% | 100.00% |
| 2 | 93,087 | 90.47% | 99.73% | 84.88% | 99.91% |
| 4 | 186,928 | 83.19% | 95.37% | 80.16% | 97.18% |

A second check mixes the [isolated Guitar-TECHS plucks](double-stops.md#what-the-measurements-cover) in pairs. The selector estimates the moving note's string and pitch before mixing. The other pluck comes from a known position on the same guitar. Each pair gets its own tuning estimate. Reference pitch comes from analysis before mixing and can contain errors.

| Voice | Notes | Frames | Before | After |
| --- | ---: | ---: | ---: | ---: |
| Held | 181 | 39,819 | 96.29% | 98.04% |
| Vibrato | 112 | 24,806 | 94.10% | 97.22% |
| Wide bend | 69 | 14,132 | 33.45% | 33.56% |

The chord tracker searches within 60 cents of the nominal pitch. On a bend across several frets, use **U** for two strings or **G** for a single line.

## Reproduce

Build the models from the linked experiments. Use the same weights for both sides. The earlier pitch implementation is in `d9094ea`. To isolate its effect, compare `string_pitch` on the same decoded notes. Each method reads the audio once. The chord benchmark supplies picks directly and uses `runs/neural.npz` to select gestures for the recorded mixtures.

```sh
for player in 00 01 02 03
do
  uv run --no-project --python 3.12 --with numpy python -m fretline.neural_benchmark --pitch --player "$player" --model "runs/temporal-without-$player.npz" --profile "runs/guitarset-without-$player.json"
done
uv run --no-project --python 3.12 --with numpy python -m fretline.neural_benchmark --pitch --model runs/ensemble-acoustic.npz
uv run --no-project --python 3.12 --with numpy python -m fretline.chord_benchmark
uv run --no-project --python 3.12 --with numpy --with scipy python -m fretline.chord_benchmark --techs data/techs
```
