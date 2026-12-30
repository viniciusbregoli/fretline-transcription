# Playing one line at a time

Press **G** in a studio file to open an isolated guitar recording. **O** or **N** also lets you toggle *Lead guitar* with **G** before importing or recording. Leave it off for chords, fingerstyle patterns and duets. The lead tracker assumes that the previous pitch stops at every new pick. It can drop real voices in an overlapping passage.

Click a gold marker or search for it with **Cmd+K** to loop the note. Try **1** for the recording, **2** for fixed-pitch tab and **3** for the same pluck with pitch movement. Use **S** to slow down, **P** to change the vertical scale and **Esc** to clear the loop.

A rise of 100 cents is one semitone. A rate of 6 Hz means six oscillations per second. A depth of ±20 cents is an estimated 40-cent peak-to-peak swing in the strongest periodic window. The tab CSV includes depth for lead takes. The pitch CSV records each measurement relative to the initial MIDI note, including the return from a bend. The MIDI export uses a four-semitone wheel range and resets the wheel when each note ends.

A rise may also be a slide. The player labels repeated changes below 3 Hz separately because they can be hard to distinguish from drift. All markers are listening suggestions. Hearing a pitch cannot prove how a hand moved.

## Command line

Fit the neural model as described in the [README](../README.md). The default model for lead mode is `runs/neural.npz`. Pass `--neural-model` to use a different fit and `--profile` for a [calibrated guitar](calibration.md).

```sh
uv run --no-project --python 3.12 --with numpy python -m fretline take.wav --lead > runs/lead.csv
uv run --no-project --python 3.12 --with numpy python -m fretline take.wav --lead --pitch > runs/lead-pitch.csv
uv run --no-project --python 3.12 --with numpy --with wasmtime python -m fretline.player take.wav --studio --lead --output runs/lead.html
```

In a paired GuitarSet studio, `--lead` applies to the solo only. The browser and Python use the same decision rules. An imported 16-bit WAV follows the same resampling path. For a saved studio with a different instrument, check or clear the profile before transcribing another recording.

## How the tracker works

The network proposes attacks and strings. Simultaneous proposals compete for a single voice based on the first voiced frames. A sharp rise in energy followed by stable pitch can restore a missed note. The hand-position search assigns strings for these additions. A repeated attack at the original note during a bend can be discarded if the waveform remains periodic through the boundary and the pitch moves continuously.

The tracker follows the fundamental every 10 ms. It can bridge gaps of up to five missing frames between compatible measurements and follow a fading note when the octave briefly dominates. It stops at a fresh pick, a sustained loss of periodicity or a departure beyond four semitones. Once a note is quiet enough, its trace can continue without contributing motion labels.

For a bend candidate the pitch has to rise through intermediate pitches and stay near the top for at least six of ten frames. The oscillation test removes local drift, checks spectral concentration, then checks for agreement a cycle apart and reversal half a cycle apart. It repeats at slower time scales if needed. Depth comes from the original contour after removing a linear trend.

## Controlled measurements

```sh
uv run --no-project --python 3.12 --with numpy python -m fretline.expression_benchmark
```

The command generates 128 isolated three-second plucks. Eight pitches cross eight pitch shapes and two timbres with different starting phases, decay, noise and optional saturation. These are development checks with known pitch curves. They do not estimate accuracy on a new player.

| Metric | Standard | Lead |
| --- | ---: | ---: |
| Matched picks out of 128 | 128 | 128 |
| Extra attacks | 6 | 0 |
| Matched bend markers out of 48 | 48 | 48 |
| Matched vibrato markers out of 64 | 31 | 64 |
| Unmatched vibrato markers | 5 | 0 |
| Frames within 10 cents out of 37,120 | 36,800 | 37,120 |

A match needs the correct starting pitch within 50 ms of the pluck. One marker of each type can match each exercise. The first and last 50 ms are omitted from curve scoring. Missing and multiply sounding frames count as misses. Lead bend heights averaged 0.98 cents absolute error. Changing the neural fit can change the results.

## Electric guitar recordings

Download `P1_techniques.zip`, `P2_techniques.zip`, `P1_singlenotes.zip` and `P2_singlenotes.zip` from [Guitar-TECHS v1](https://zenodo.org/records/14963133) into `data/techs`. Keep the archives zipped.

```sh
uv run --no-project --python 3.12 --with numpy --with scipy python -m fretline.expression_benchmark --techs data/techs
```

Each line reports one recording. The table counts candidate markers on amplifier-microphone takes using the original neural fit and no guitar profile. Both players informed development. The dataset identifies the exercise in each take. It does not give a verified technique or continuous curve for every note. More markers alone do not establish greater accuracy.

| Guitarist and exercise | Standard | Lead | What is counted |
| --- | ---: | ---: | --- |
| P1 vibrato | 11 | 119 | Repeated pitch movement |
| P2 vibrato | 0 | 50 | Repeated pitch movement |
| P1 bends | 36 | 60 | Rising pitch |
| P2 bends | 21 | 25 | Rising pitch |
| P1 and P2 plain notes | 1 | 0 | Repeated pitch movement |
| P1 and P2 palm mute | 3 | 0 | Repeated pitch movement |
| P1 and P2 palm mute | 0 | 3 | Rising pitch |

On P1's 528-second vibrato take, the amount of audio with at least one measured pitch rose from 237.78 to 394.94 seconds. The P2 take has many slower changes. The lead detector can miss shallow motion and can still confuse a muting transient with a bend. On both players the direct and microphone channels are two recordings of the same playing. They are reported separately.

Audio credit goes to Hegel Emmanuel Pedroza Villalobos, Termeh Taheri, Wallace Abreu, Ryan Corey and Iran R. Roman. [Guitar-TECHS v1](https://doi.org/10.5281/zenodo.14963133) is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The analysis converts recordings to mono at 16 kHz. See Hegel Pedroza et al., *Guitar-TECHS*, ICASSP 2025.
