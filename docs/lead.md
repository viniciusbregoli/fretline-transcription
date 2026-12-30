# Playing one line at a time

Press **G** in a studio file to open an isolated guitar recording. **O** or **N** also lets you toggle *Lead guitar* with **G** before importing or recording. Leave it off for chords, fingerstyle patterns and duets. The lead tracker assumes that the previous pitch stops at every new pick. It can drop real voices in an overlapping passage.

Click a gold marker or search for it with **Cmd+K** to loop the note. Try **1** for the recording, **2** for fixed-pitch tab and **3** for the same pluck with pitch movement. Use **S** to slow down, **P** to change the vertical scale and **Esc** to clear the loop.

A rise of 100 cents is one semitone. A rate of 6 Hz means six oscillations per second. A depth of ±20 cents is an estimated 40-cent peak-to-peak swing in the strongest periodic window. The tab CSV includes depth for lead takes. The pitch CSV records each measurement relative to the initial MIDI note, including the return from a bend. The MIDI export resets the pitch wheel when each note ends. Its range is an octave on strings with slides and four semitones on the other strings.

A [pre-bend](prebends.md) begins above the written fret and releases onto it. A [slide marker](slides.md) suggests the pitch crossed one or more frets on the same string. The player labels repeated changes below 3 Hz separately because they can be hard to distinguish from drift. All markers are listening suggestions. Hearing a pitch cannot prove how a hand moved.

The [IDMT benchmark](idmt.md) checks the markers against notes labeled by technique. It counts how often the tracker finds the starting pitch and timing even when it misses the bend. The [fast bend measurements](fast-bends.md) compare two versions on those same phrases.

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

A higher proposal sometimes falls in the middle of a bend. For example, in the P1 amp recording at 245.68 seconds, one of our models heard another attack 300 ms into the rise. With lead tracking the whole note starts at C#4 and rises by about 219 cents. The tracker tests how quickly the pitch rises and how often the rise accelerates. A series of quick steps can indicate separate frets. It compares samples one local period apart in overlapping 20 ms windows and requires the first note’s trace to reach past the proposed pick. A sharp waveform change keeps the two attacks separate. A very smooth slide can still look like a bend.

The tracker follows the fundamental every 10 ms. It can bridge gaps of up to five missing frames between compatible measurements and follow a fading note when the octave briefly dominates. It stops at a fresh pick, a sustained loss of periodicity or a departure beyond four semitones. Once a note is quiet enough, its trace can continue without contributing motion labels.

For a bend candidate the pitch has to rise through intermediate pitches and stay near the top for at least six of ten frames. The oscillation test removes local drift, checks spectral concentration, then checks for agreement a cycle apart and reversal half a cycle apart. It repeats at slower time scales if needed. Depth comes from the original contour after removing a linear trend.

### Vibrato on a short note

When the longer test fails, the tracker at `a294498` checks for two peaks around a trough or two troughs around a peak. It requires a reversal on both sides. A trill can look similar because the pitch window blurs the step between frets. Each half-cycle must spend enough time moving, and the waveform must repeat at the measured pitch in each 10 ms block between peaks. The tracker estimates rate from the time between peaks and depth from their distance to the trough. It uses the [local waveform fit](fast-bends.md) to refine the pitch through the turns.

On the 198 [IDMT guitar phrases](idmt.md), lead mode marked 82 of 126 labeled vibratos, up from 58 at `b758b08`. Both versions had six unmatched markers. The new matches included 11 on AR, seven on FS and six on LP. The tracker still misses some short notes where the recorded pitch has only one swing or drifts in one direction. These labels informed the test. They give no reference rate or depth.

The following runs start from audio alone. Each seed generates 256 plucks at constant depth and 256 with growing depth, between 1.9 and 2.35 cycles long. Rates range from 4 to 8.2 Hz. A match requires the right attack within 50 ms and the right starting pitch. The controls include a single rise and fall, tremolo, a semitone trill and beating between two nearby tones.

| Seed | Matches before / 512 | After / 512 | Markers on 1,024 controls | Mean rate error on steady matches | Mean depth error on steady matches |
| --- | ---: | ---: | ---: | ---: | ---: |
| 446 | 2 | 505 | 0 | 0.032 Hz | 1.01 cents |
| 392491 | 1 | 498 | 0 | 0.031 Hz | 1.01 cents |

These deliberately short examples rarely meet the original duration requirement. They isolate the fallback test. The existing test still handles longer regular vibrato first.

```sh
uv run --no-project --python 3.12 --with numpy python -m fretline.quick_benchmark --vibrato --model runs/ensemble-electric.npz
uv run --no-project --python 3.12 --with numpy python -m fretline.quick_benchmark --vibrato --model runs/ensemble-electric.npz --seed 392491
```

For the earlier result use the benchmark at `7bdcb61` with the lead tracker at `b758b08`. Divide the accumulated error by the number of matches in each condition.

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

### A proposed attack in the middle of a bend

These tests supply two candidate attacks directly to the lead tracker. They isolate its decision to merge the higher note. No trained weights are needed.

```sh
uv run --no-project --python 3.12 --with numpy python -m fretline.expression_benchmark --boundaries
uv run --no-project --python 3.12 --with numpy python -m fretline.expression_benchmark --boundaries shifted
```

| Trial | Complete bends | Other changes joined |
| --- | ---: | ---: |
| Proposal at the center of the rise | 144 of 144 | 0 of 576 |
| Proposal shifted by up to 20 ms | 180 of 180 | 0 of 720 |
| Shifted with noise and three reflections | 179 of 180 | 0 of 720 |

Each rise spans one to three semitones. The first set uses eight starting pitches, three rise times and two distortion settings. The other sets vary pitch and rise time with a separate random seed. A complete bend keeps the original pitch as one note, covers at least 1.1 seconds of the 1.2-second pluck and comes within 10 cents of the intended height. Controls use stepped slides, abrupt pitch changes, fresh picks and overlapping tones. A rejected merge only means the detector kept the boundary. Either note can still be lost in later tracking.

On 150 GuitarSet solos, enabling this rule left the lead results unchanged. We used the temporal models excluding each player for 00 through 03 and a two-network development fit for 04. The exercises and these recordings informed the rule. Player 05 stays reserved.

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
