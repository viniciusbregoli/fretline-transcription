# Where a fast bend starts

When a bend is already moving at the pick, the network sometimes reports only the pitch at the top. Other times it reports two picks. In lead mode the tracker now checks short increases in level for a continuous rise. It can recover an earlier starting fret or keep a single note through the rise.

A change of fret looks smoother through a 40 ms pitch window. The tracker compares the samples half a period before and after each instant, using the estimated pitch to set the period. A fresh pick or a change of fret often interrupts that repetition. The check runs in 10 ms blocks. Gaps filled for playback cannot establish a bend on their own. The middle of the rise has to last at least four frames, which can miss a very fast bend.

## Labeled guitar phrases

On the 198 [IDMT phrases](idmt.md), these are lead mode results with the electric ensemble and automatic string estimates at `eeba288` and `3b41228`. These recordings informed the rules. The labels identify the technique. They do not specify the continuous trajectory. A hit requires the correct pitch and a pick within 50 ms.

| Measurement | Earlier | Fast bend check |
| --- | ---: | ---: |
| Annotated bends with a matching pick, out of 162 | 104 | 132 |
| Correct bend markers / all bend markers | 59 / 86 | 116 / 127 |
| Bend F1 | 47.58% | 80.28% |
| Correct bend markers including the string | 44 | 91 |
| Bends under 240 ms, out of 51 | 1 | 18 |
| Slides marked as bends, out of 90 | 2 | 1 |
| Correct vibrato markers / all vibrato markers | 59 / 65 | 58 / 64 |
| Note F1 on the 63 phrases with pitch motion labels | 87.63% | 89.73% |

With six open strings for calibration, tab F1 on the 63 phrases rose from 69.59% to 71.26%. Calibration helped many ordinary notes but gave fewer correct strings on bends than automatic estimates, 81 versus 91. A moving pitch is harder to compare with the steady partials of a calibration note.

## Known pitch motion

Each synthetic run renders 180 rises, 180 rises with a release and 720 controls. The controls include stepped slides, a direct change of pitch, a second pluck and vibrato. The durations range from 160 to 480 ms. Each condition includes six pitches, one to three semitones of motion and both linear and saturated signals. Each seed changes phase, tuning and noise while keeping the same shapes.

| Input | Bend matches / 360 | Height within 20 cents | Markers on 720 controls |
| --- | ---: | ---: | ---: |
| Earlier tracker, audio only | 203 | 203 | 1 |
| New tracker, audio only | 349 | 337 | 0 |
| New tracker, supplied pick | 349 | 338 | 0 |
| New tracker, supplied pick one semitone high | 277 | 266 | 0 |
| Audio only, seed 84927 | 350 | 336 | 0 |
| Audio only, seed 1186251 | 353 | 339 | 0 |

The generated controls test specific mistakes. A real slide can have much smoother pitch motion and a different attack. On the P1 and P2 Guitar-TECHS single-note exercises, both versions gave zero bend markers on both the microphone and direct signal. On their bending exercises the two microphone counts changed from 60 and 27 to 61 and 25. Take names alone cannot tell which detections were correct.

```sh
uv run --no-project --python 3.12 --with numpy python -m fretline.quick_benchmark
uv run --no-project --python 3.12 --with numpy python -m fretline.quick_benchmark --high
uv run --no-project --python 3.12 --with numpy python -m fretline.quick_benchmark --model runs/ensemble-electric.npz
uv run --no-project --python 3.12 --with numpy python -m fretline.quick_benchmark --model runs/ensemble-electric.npz --seed 84927
uv run --no-project --python 3.12 --with numpy --with scipy python -m fretline.idmt_benchmark
uv run --no-project --python 3.12 --with numpy --with scipy python -m fretline.idmt_benchmark --calibrated
```

For the earlier audio result, use the same benchmark module with the lead tracker at `eeba288`. The default seed is 446. The earlier tracker predates this module.
