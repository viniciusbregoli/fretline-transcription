# Guitar phrases with labeled techniques

The [IDMT-SMT-GUITAR collection](https://www.idmt.fraunhofer.de/en/publications/datasets/guitar.html) provides the played string, the pitch and a technique label for each event in the phrases. This makes it possible to ask how many bend markers land on an annotated bend. The file does not give a continuous pitch reference for those bends.

Download [IDMT-SMT-GUITAR V2](https://doi.org/10.5281/zenodo.7544110) from Fraunhofer IDMT into `data/`. Keep the archive zipped. The record lists [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/). Fretline uses these recordings locally for evaluation. The [electric ensemble](extended.md) was fitted on other datasets.

```sh
uv run --no-project --python 3.12 --with numpy --with scipy python -m fretline.idmt_benchmark
uv run --no-project --python 3.12 --with numpy --with scipy python -m fretline.idmt_benchmark --calibrated
```

## Six open notes

For the second run the benchmark takes the open note from the start of each of six separate fret runs in dataset 2. It uses the annotations to cut those six clips and arranges them from low E to high E with 200 ms gaps. The studio's [calibration algorithm](calibration.md) estimates the six coefficients. Only the matching instrument's phrases and exercises are scored. The fret runs themselves are excluded from calibrated evaluation.

On 198 phrases with 4,041 reference notes, the standard decoder produced 3,797 notes and matched 3,341 pitches in both runs. Six open plucks per instrument gave 300 more correct strings and 259 more matches including release time. The rows below use the same weights at `f11ea1c`.

| Guitar | Phrases | Automatic tab F1 | Calibrated tab F1 | Automatic with end | Calibrated with end |
| --- | ---: | ---: | ---: | ---: | ---: |
| Aristides | 66 | 65.46% | 73.02% | 56.68% | 63.19% |
| Fender Stratocaster | 66 | 64.20% | 70.22% | 55.32% | 60.96% |
| Gibson Les Paul | 66 | 60.55% | 69.92% | 52.63% | 60.32% |
| All three | 198 | 63.41% | 71.06% | 54.89% | 61.50% |

## Measuring a gesture

A match requires the same MIDI pitch at the attack within 50 ms, one to one. Tab matches also require the string. The end check allows 50 ms or 20% of reference duration, whichever is larger. A marker must also have the requested technique. The benchmark keeps all predicted markers in the denominator. F1 is twice the number of matches divided by the sum of the reference and prediction counts.

| Mode on all 198 phrases | Technique | Labeled | Pitch and time found | Markers | Matched markers | Marker F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Standard | Bend | 162 | 48 | 55 | 29 | 26.73% |
| Lead | Bend | 162 | 104 | 86 | 59 | 47.58% |
| Standard | Vibrato | 126 | 121 | 68 | 64 | 65.98% |
| Lead | Vibrato | 126 | 121 | 65 | 59 | 61.78% |

The 63 phrases labeled with a bend, slide or vibrato appear separately under `phrases_moving`. With automatic profiles, lead mode improved note F1 on those recordings from 78.98% to 87.63%. Over all 198 phrases it fell from 85.25% to 77.14%. Lead mode follows one pitch and loses simultaneous notes. It caught only one of the 51 bends shorter than 240 ms. These numbers describe the initial benchmark. The labels informed subsequent development.

## Other recordings

The benchmark reads the first three datasets in the V2 archive. Dataset 4 has different annotation tasks. The following results use standard mode and automatic profiles.

| Group | Clips | Reference events | Note F1 | Tab F1 | Tab F1 with end |
| --- | ---: | ---: | ---: | ---: | ---: |
| Single notes | 312 | 312 | 99.68% | 79.49% | 79.49% |
| Chords | 88 | 484 | 97.17% | 90.87% | 77.65% |
| Fret runs | 18 | 378 | 80.47% | 67.81% | 67.55% |
| Exercises | 45 | 462 | 53.90% | 32.23% | 23.51% |
| Pieces | 5 | 90 | 84.92% | 70.39% | 60.34% |

The exercises include 216 dead notes and 90 harmonics. The pitch of a harmonic can disagree with open pitch plus touched fret. The archive also has this discrepancy on 11 of 90 events in the pieces. `different_fret` counts such references. `tabs` counts sounding pitch and string, while `frets` also checks the printed fret. For example, the five pieces have 63 tab matches and 62 printed-fret matches.
