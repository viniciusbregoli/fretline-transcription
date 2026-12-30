# Two notes, four ways

Play the recording with **Space**. All four gestures use the B string. The first two go from A4 to B4. The last two return from B4 to A4. On the neck, watch the fret during the release. The finger stays at fret 10 even as the note begins two semitones high.

| Time | Take | What the player does |
| --- | --- | --- |
| 0.12 s | 120-08 | Bend fret 10 up a tone |
| 1.37 s | 65-20 | Slide from fret 10 to 12 |
| 2.62 s | 123-08 | Pick the already raised string at fret 10, then release it |
| 3.87 s | 65-62 | Slide from fret 12 to 10 |

**R** switches between two readings of the same audio at the same instant. For a closer look, press **Home**, **K**, **K**, **K** and then **R**. The automatic reading put all four notes on G. After six isolated open plucks from this guitar, the estimates moved to the B string. Both readings kept the same attacks and pitch traces. Press **H** to audition a position with the sampled instrument. Press **1** to return to the recording.

The study was chosen to illustrate an error. The string labels come from the filenames, the fretted notes from checking the pitches and the times from the arrangement. The model only receives the audio and, for the second tab, a measured [string profile](calibration.md). Changing tabs does not calibrate your own imports. Use **I** and a recording of your guitar to do that.

## Play by ear

Press **0**. Guess whether the finger stayed at the same fret (**B**, bend or release) or moved between frets (**S**, slide). **Space** replays the mystery take. **H** halves the speed. Each answer reveals two measured curves. Mint follows the mystery take and gold follows the other way to play the same interval. Press **B** and **S** again to compare the two recordings. The first choice counts.

**N** advances to the next take or starts a new round. After the eighth take, **M** repeats just the misses. **Esc** returns to your place in the tab. **?** and **Cmd+K** show commands. The extra four examples move one semitone on the high E string between frets 5 and 6. Answers use the original technique labels even after a tab edit. The different durations and playing styles can also give clues.

## Calibration across recordings

On the [EG-IPT recordings](https://zenodo.org/records/15205644), we compared the ensemble’s automatic profile selection with a profile measured from six open staccato takes for each signal path. Calibration plucks were excluded from scoring. Each slide or pre-bend must first have a single detected attack and the right interval. A slide must match the labelled distance in frets. A pre-bend must be within 50 cents of the labelled height.

| Signal | Gesture | Clips | One attack and interval | Also right string, automatic | Also right string, calibrated |
| --- | --- | ---: | ---: | ---: | ---: |
| Both pickups, direct | Slide | 492 | 457 | 363 | 456 |
| Both pickups, direct | Release | 88 | 88 | 64 | 88 |
| Bridge, dynamic mic | Slide | 492 | 418 | 331 | 418 |
| Bridge, dynamic mic | Release | 89 | 88 | 67 | 87 |
| Neck, ribbon mic | Slide | 492 | 428 | 339 | 427 |
| Neck, ribbon mic | Release | 88 | 83 | 61 | 82 |
| Total | | 1,741 | 1,562 | 1,225 | 1,558 |

These are isolated gestures from the same guitar and performer. The string columns count matches out of all 1,741 target clips. These counts do not penalize false markers on other techniques. See [slides](slides.md) and [pre-bends](prebends.md) for those controls. No fretted pitch or onset tolerance is tested in this table.

## Reproduce

Use the [electric ensemble](electric-training.md) with estimated string profiles and the [sampled instrument](electric.md). Keep the EG-IPT archive zipped. The example uses the direct signal from both pickups. The additional high E takes are 139-02, 48-10, 157-02 and 48-76. Recordings are resampled to 16 kHz with matched peak levels and a 20 ms fade at the end. The main four start two beats apart at 96 BPM. Open strings are the six staccato takes ending in `-02`, low to high with 200 ms of silence after each.

```sh
uv run --no-project --python 3.12 --with numpy --with scipy --with mido --with wasmtime python -m fretline.string_study --archive data/EG-IPT.zip
uv run --no-project --python 3.12 --with numpy --with scipy python -m fretline.egipt_benchmark --kinds slide bend --calibrated
```

Repeat the benchmark without `--calibrated` for automatic selection. Use `--pickup bridge --mic dyn` and `--pickup neck --mic rib` for the other signal paths.

[EG-IPT](https://doi.org/10.5281/zenodo.15205644) by Marco Fiorini, Nicolas Brochec, Joakim Borg and Riccardo Pasini is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
