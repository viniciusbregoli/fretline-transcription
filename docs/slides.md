# One pick across several frets

In **G** lead mode, look for a slide in **Cmd+K** or pick a gold marker. The string stays the same while the fretboard dot follows the pitch. `5/12` goes from fret 5 up to 12. `12\5` goes down to fret 5. **1** plays the take, **2** holds the starting pitch and **3** plays the measured path. **F** lets you try the slide and compares the landing time from the pick.

Use **X** to change the distance in whole frets. **0** straightens the pitch and **M** restores the measurement in this editor. **C** copies the shape, **J** and **K** change notes and **V** fits it to the new duration. Both ends need to fit on frets 1 to 22 of one string. A slide must start from a fretted note. Try another string with **E** if a note sits too close to the nut.

The tab CSV adds `possible_slide_to_fret` when needed. Pitch CSV keeps the original pick as the reference for cents. MIDI sets the pitch wheel range per string, so a slide can travel past four semitones. MusicXML adds the destination as a text technique on the original attack. A second note in the score would add a pick. Use MIDI for the actual path.

## How a slide is detected

The lead tracker looks for a stable pitch followed by a short run of steps and a settled target one to eleven frets away. The ordinary pitch estimator averages over 40 ms. To see what it missed, the detector compares samples one period apart in overlapping 5 ms windows, every 2.5 ms. It fits the local change in period from the waveform slopes. A fresh attack can break periodicity. A smooth bend usually lacks the abrupt change at a fret boundary.

A one-fret slide can sound much like a hammer-on or pull-off. The detector looks for a small pitch change against the direction of travel before the step. This rejects some real slides too. If the landing is brief, noisy or followed immediately by another note, the tracker may leave the original picks alone. In chords and double stops it leaves the job to the polyphonic tracker.

## Labeled guitar phrases

Use the two [IDMT commands](idmt.md). The table compares the same neural predictions and dominant pitches before and after joining slides. The earlier version was `9380280`. These are development measurements on repeated material across three guitars.

| Lead mode | Slides | Start within 50 ms at the right pitch | Voiced frames inside the labeled slide | Reached the landing |
| --- | ---: | ---: | ---: | ---: |
| 198 phrases, before | 90 | 84 | 1,961 / 4,788 (40.96%) | 18 |
| 198 phrases, after | 90 | 87 | 3,862 / 4,788 (80.66%) | 68 |
| 45 exercises, before | 21 | 14 | 240 / 4,592 (5.23%) | 0 |
| 45 exercises, after | 21 | 21 | 4,507 / 4,592 (98.15%) | 20 |

Coverage counts measured samples of the note matched at the initial pitch and onset. Unmatched attacks contribute no samples. A landing needs at least three measurements in the last 38% of the annotated duration, excluding the last 20 ms, with median pitch within 40 cents of the annotated destination. This check also counts unmarked curves. The dataset gives no frame-level pitch reference along the way.

On the phrases, 63 of 64 markers matched a labeled slide, with the correct direction and distance on all 63. Slide F1 was 81.82%. Among those 63, the tracker chose the labeled string 53 times automatically and 59 times with [open-string calibration](calibration.md). On the exercises all 21 markers matched, but the string was right only once automatically and 19 times after calibration. Correct pitch alone gives little evidence of the starting fret.

## Isolated controls

The [EG-IPT archive](https://doi.org/10.5281/zenodo.15205644) by Marco Fiorini, Nicolas Brochec, Joakim Borg and Riccardo Pasini is available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The first run uses both pickups into a direct input. The second uses a bridge pickup through the cabinet recorded with a Shure SM57. We tested this second setup after fixing the detector settings. Both come from the same performer and guitar. The controls differ because the second run omits vibrato.

```sh
uv run --no-project --python 3.12 --with numpy --with scipy python -m fretline.egipt_benchmark
uv run --no-project --python 3.12 --with numpy --with scipy python -m fretline.egipt_benchmark --pickup bridge --mic dyn --kinds slide hammer-on pull-off bend staccato
```

| Clip-level check | Both pickups, direct | Bridge pickup, SM57 |
| --- | ---: | ---: |
| Slide found | 458 / 492 | 418 / 492 |
| One pick and correct interval size | 457 / 492 | 418 / 492 |
| Also correct string | 363 / 492 | 331 / 492 |
| Hammer-on marked as slide | 4 / 360 | 6 / 360 |
| Pull-off marked as slide | 17 / 360 | 27 / 360 |
| Bend marked as slide | 0 / 182 | 2 / 183 |
| Staccato marked as slide | 0 / 138 | 0 / 138 |
| Vibrato marked as slide | 0 / 190 | Unmeasured |

The filenames distinguish one and two frets. They give no signed interval or attack timing. The benchmark scores an interval only for one slide marker in the clip. String credit also requires a single detected attack. These are short isolated techniques, so the results say little about consecutive slides inside a fast run.
