# Letting a string ring

An A at fret 5 of the high E can keep ringing under a G at fret 8 of the B string. Playing the G at fret 3 of the high E would stop the A. The decoder now considers that difference even when the picks are far enough apart to count as separate attacks.

Each of 19 hand positions keeps the most recent pick on each string. For a new chord, the search first chooses a predecessor for each position using the accumulated cost and the distance moved. It then scores the possible strings, including how much sustain each assignment would cut off. This approximation can discard a slightly more expensive predecessor that would have left a better string free.

The first pair of quiet activity frames marks a possible release. Overlaps up to 20 ms are free. Each further 20 ms costs 0.25, up to 1.5. Repeated picks at the same pitch are exempt. If a new note has to use an occupied string, the old note ends there. The [double stop option](double-stops.md) can require distinct strings even when a difficult stretch outweighs the sustain penalty.

When a guitar profile is available, either measured or estimated automatically, a shift costs 0.75 per fret up to five frets. A longer jump costs the same as five. The preference for a lower position increases from 0.01 to 0.04 per fret per group. Without a profile, only the sustain rule changes.

## Measurements

The same [ensemble weights](extended.md) and automatic profiles ran at `961d9f7` and `fb8200b`. Tab F1 requires a matching pitch and string within 50 ms. The end check also requires the release within 50 ms or 20% of reference duration, whichever is larger. These recordings informed development. GuitarSet player 05 remains reserved.

| Recording | Earlier tab F1 | New tab F1 | Earlier with end | New with end |
| --- | ---: | ---: | ---: | ---: |
| GuitarSet 04, 30 solos | 89.06% | 89.18% | 82.69% | 82.81% |
| GuitarSet 04, 30 rhythm parts | 80.58% | 80.65% | 64.46% | 64.62% |
| Guitar-TECHS P3, 12 amp takes | 59.01% | 64.23% | 49.32% | 55.71% |
| P3, same performances direct | 61.33% | 62.29% | 50.54% | 52.89% |

P3 piece 04 accounts for 59 of the 81 extra amp matches. Without it, amp tab F1 went from 62.30% to 63.86%. Of 468 pickup events at frets 12 through 22, amp matches rose from 265 to 271 and direct matches rose from 258 to 261. The MIDI pickup can miss a pick or report a new pitch during a bend.

| P3 piece | Reference | Amp before | Amp after | Direct before | Direct after |
| --- | ---: | ---: | ---: | ---: | ---: |
| 01 | 225 | 96 | 94 | 86 | 82 |
| 02 | 215 | 123 | 132 | 121 | 122 |
| 03 | 72 | 66 | 66 | 66 | 66 |
| 04 | 167 | 35 | 94 | 93 | 103 |
| 05 | 82 | 53 | 53 | 54 | 55 |
| 06 | 240 | 136 | 142 | 140 | 141 |
| 07 | 119 | 49 | 55 | 48 | 49 |
| 08 | 122 | 75 | 75 | 69 | 66 |
| 09 | 94 | 65 | 65 | 67 | 66 |
| 10 | 174 | 59 | 60 | 63 | 69 |
| 11 | 87 | 53 | 53 | 56 | 56 |
| 12 | 165 | 104 | 106 | 103 | 106 |

Run both revisions against the same files. The electric benchmark returns counts per piece in addition to pooled scores.

```sh
uv run --no-project --python 3.12 --with numpy python -m fretline.neural_benchmark --model runs/ensemble-acoustic.npz --pitch
uv run --no-project --python 3.12 --with numpy --with scipy --with mido python -m fretline.electric_benchmark --model runs/ensemble-electric.npz
```
