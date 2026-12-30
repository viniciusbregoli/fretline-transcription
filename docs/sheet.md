# Read the whole performance

Open a [studio](library.md), press **/** and choose **4** for Rock in C#. Press **,** to open the sheet. The solo and rhythm parts share a 90 BPM grid. Press **L** to repeat the current bar. **Shift+]** adds the next bar. Use **S** to slow down and **B** for an audible count on each beat. Press **R** to switch parts at the same time.

The high E string runs across the top. The number on a string is a fret. A thick line carries a note to its release. A short arc at a bar line marks a note still ringing from the previous measure. A small **b** marks a possible bend, **pb** a [pre-bend](prebends.md) and **~** vibrato. A [slide](slides.md) gives both frets, as in `5/7` or `7\5`. The copper line above the strings shows the shape of each marked pitch movement within the bar. Each line has its own vertical scale. The label gives the slide frets, bend or release in cents, or vibrato rate in Hz.

| Keys | Action |
| --- | --- |
| Space, 1, 2, 3 | Play or pause, choose recording, straight tab or tab with pitch. The listening modes follow the player’s instrument setting. |
| [ and ] | Go to the previous or next bar. A running loop moves with you. |
| L, Shift+[ and Shift+] | Start or release a bar loop. Extend from the anchor bar in either direction. Shift-click a bar to set the other end. |
| S, B | Cycle playback speed, toggle the metronome. Closing the sheet stops the click. |
| J, K, . and + | Visit the previous or next note, [edit the selected note](note-editing.md) or insert a pick. |
| Cmd+Z, Cmd+Shift+Z | Undo or redo a note edit. |
| R | Switch between paired recordings or two tabs of one recording. |
| G | Open the beat grid controls. Enter a BPM between 30 and 300. |
| Y, H, D | Tap tempo, halve or double the tempo. While playing, tap along at the current playback speed. |
| Up, Down, M | Adjust by one BPM. Cycle through 2, 3, 4 or 5 quarter notes per bar. |
| A, 0 | Place beat one at the playhead, reset to the initial estimate. |
| T, Cmd+P | Save text tab or open the print dialog to print or save a PDF. |
| X, Shift+X | Save the current part as MusicXML, or both guitars in a duet. |
| Cmd+S | Save a player with the revised beat grid, including its paired part. |
| ?, Cmd+K, Esc | Search sheet commands or return to the player. Ctrl works in place of Cmd. |

A bar marked **P** is a pickup before the first complete bar. The count below each string group follows the displayed time signature. To include an early pick on beat one, playback can start a little before the grid line. The text export uses **b** followed by the bend target in frets, rounded to the nearest half fret. For instance, `3b5` means fret 3 bending toward the pitch of fret 5.

## Open the tab in a notation editor

In the sheet, press **X** for a MusicXML 4.0 file. **Shift+X** includes solo and rhythm as two parts on a common grid. Two estimates of the same recording count as alternate readings. In that case use **R**, then **X**, to export the other one.

The file includes a six-line TAB staff in standard tuning with [string and fret numbers](https://www.w3.org/2021/06/musicxml40/tutorial/tablature/). When one note continues through another attack, its pitch stays tied across the chord change. The last measure includes rests to complete the bar. An opening pickup has the same duration in both parts even if one guitar begins with a rest.

The first attack carries the estimated bend in semitones. A sustained return after the peak adds a [negative bend amount for the release](https://www.w3.org/2021/06/musicxml40/musicxml-reference/elements/bend-alter/). The vibrato rate and available depth are [technical text](https://www.w3.org/2021/06/musicxml40/musicxml-reference/elements/other-technical/). Notation software varies in how it displays or plays these markings. Use **M** in the main player for the original timing and pitch wheels, or **W** for rendered audio.

## How the grid is built

Fretline groups strummed strings within 45 ms, or 11% of a beat for a faster pulse. Repeated picks on the same string stay separate. It rounds positions to sixteenths, refining to thirty-seconds or sixty-fourths for collisions. If two attacks still coincide on one string, it moves the later one forward one slot. Display spacing expands around close frets. This affects the sheet. The audio and original-time MIDI, tab CSV and pitch CSV retain the unrounded pick times.

The estimator checks a constant pulse over the first minute from the opening pick. It looks at how the attacks line up with a beat and its subdivisions. Lower notes, chords and longer gaps get a little more weight. The search favors tempos near 109 BPM when several pulses fit. The initial downbeat is the first pick or zero if it falls in the first 90 ms. The default meter is 4/4. In a sparse passage or one without a clear tempo, **Free** means a provisional 100 BPM guide. Enter your own tempo or tap it in. Long pauses, pickups, changing tempo and swing can need manual adjustment.

## Tempo evaluation

Run the following from the project root with Node.js available and the [acoustic ensemble](extended.md) in place.

```sh
uv run --no-project --python 3.12 --with numpy python -m fretline.tempo_benchmark
```

The benchmark runs the same JavaScript as the sheet, passing only detected note times, releases and pitches. It counts a recording if the estimated tempo is within 2% of the annotated GuitarSet tempo. Free timing counts as a miss. It scores tempo alone, without grading the position of the bar lines.

| Player 04, 30 pieces | Within 2% |
| --- | ---: |
| Solo | 22 |
| Rhythm | 25 |
| Both parts together | 25 |

On paired parts the misses were 200 and 187 BPM heard at half tempo, 68 BPM heard at 136, and 88 and 84 BPM heard at 132 and 126. These last two ratios reflect the ambiguity between three subdivisions at the slower tempo and two at the faster one. We chose the scoring weights on player 04. Player 05 remains reserved.
