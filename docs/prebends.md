# Picking a bent string

A pre-bend starts with the string already stretched. Suppose a guitarist holds fret 10 on the B string, bends up a whole tone, picks and then releases. The first pitch is B4. The finger stays at fret 10 throughout the descent to A4. A slide down from fret 12 can sound close to it, but starts at a different fret.

In lead mode, search for `Pre-bend` in **Cmd+K** to loop a candidate. **1** plays the recording. **2** plays the unbent fret. **3** starts at the raised pitch and follows the release. **X** changes the height and **F** compares how far and when you let go. Use **T** to export the tab with `possible_prebend_cents` and **C** for the measured pitches.

The sheet marks a pre-bend with **pb**. In text tab, `10pb12r10` means a full step up before the attack, followed by a release. MIDI sets the pitch wheel before the note-on event. MusicXML keeps the lower fret and marks the [pre-bend](https://www.w3.org/2021/06/musicxml40/musicxml-reference/elements/pre-bend/) and [release](https://www.w3.org/2021/06/musicxml40/musicxml-reference/elements/bend-alter/) on that same attack.

## Following a descent

The tracker first checks for [slides](slides.md). On the remaining picks, it looks for a high start followed by a smooth descent onto a sustained fret pitch. It checks for a single acceleration, an audible transition and no rapid return to the top. An extra attack proposed during this motion can belong to the same pick. The landing supplies the fret, while the recording supplies the pitch trajectory. On slow releases the tracker looks another 150 ms ahead for a more stable pitch before measuring height.

This can miss a short or very fast release. A pull-off can pass the same checks. Treat the marker as a fingering suggestion. The detector assumes one voice and a fretted landing. It cannot recognize a note that stays bent for its entire duration.

## Isolated electric takes

The [EG-IPT](https://doi.org/10.5281/zenodo.15205644) recordings use the same guitar and performer, with different pickups and signal paths. The first two rows informed development. The detector was fixed at `c4cbc8d` before checking the neck pickup. The filenames specify interval size and string. They do not supply an exact pitch curve or starting time.

| Setup | Clips | Downward bends | Detected as one pick with correct interval | Also correct string | False markers |
| --- | ---: | ---: | ---: | ---: | ---: |
| Both pickups, direct | 1,722 | 88 | 88 | 64 | 0 |
| Bridge, SM57 | 1,533 | 89 | 88 | 67 | 0 |
| Neck, ribbon mic | 1,723 | 88 | 83 | 61 | 2 |

An interval match requires a measured excursion within 50 cents of one or two semitones, with a single predicted attack. The two false markers were pull-offs. The controls include upward bends, slides, hammer-ons, pull-offs and staccato. The direct and ribbon runs also include vibrato. The [slide benchmark](slides.md) describes the archive and model.

```sh
uv run --no-project --python 3.12 --with numpy --with scipy python -m fretline.egipt_benchmark
uv run --no-project --python 3.12 --with numpy --with scipy python -m fretline.egipt_benchmark --pickup bridge --mic dyn --kinds slide hammer-on pull-off bend staccato
uv run --no-project --python 3.12 --with numpy --with scipy python -m fretline.egipt_benchmark --pickup neck --mic rib
```

## Known motion

```sh
uv run --no-project --python 3.12 --with numpy python -m fretline.quick_benchmark --prebends --seed 73117
uv run --no-project --python 3.12 --with numpy python -m fretline.quick_benchmark --prebends --seed 73117 --model runs/ensemble-electric.npz
```

Each command tests 300 pre-bends with releases lasting 110 to 480 ms and up to three semitones of pitch travel. The first supplies the starting note and an extra proposed pick halfway through the release. The second starts with audio. Both found one pick at the right fret pitch and onset within 50 ms on 297 examples. Height was within 10 cents on 293 examples. Of 32,010 interior pitch frames, 31,444 were within five cents, counting missed notes against the score. Each run also had 1,200 controls with no false pre-bend markers. These synthetic notes use a short harmonic series and saturation. Real playing can include fretting noise, other ringing strings and irregular pitch changes.
