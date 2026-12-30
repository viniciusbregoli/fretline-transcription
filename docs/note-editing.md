# Fix a missed pick or move a bend

In a neural player, select a fret in the tab or use **J** and **K**. Press **.** to edit that note. Press **+** in the player to add one at the playhead.

Try the first bend in the [study library](library.md).

1. Press **.**, then **Up**. The C#4 on the G string moves from fret 6 to 7. The bend and release go with it.
2. **Shift+Right** delays the pick by 100 ms. Drag the right edge of the mint bar or type 2.50 into Length to shorten the note. Tab out of the field to resume shortcuts.
3. Press **Z** to preview on the recorded guitar. Use **P** to hear the proposed phrase and **R** to compare the same interval in the original.
4. **Enter** applies one edit. **Esc** discards the draft. In the player, **Z** switches to the retuned recording, **3** plays the applied changes and **W** exports a WAV. **1** always plays the original.
5. **Cmd+Z** undoes the change. **Cmd+Shift+Z** redoes it. Use **Cmd+S** to save the current take and both parts if present. Ctrl also works.

## Inside the editor

| Keys | Action |
| --- | --- |
| 1 through 6 | Select a string and keep the fret. To move the same pitch to another string use **E** in the player instead. |
| Up, Down | Move a fret. Hold Shift to move an octave within frets 0 to 22. |
| Left, Right | Move the pick and release by 10 ms. Hold Shift for 100 ms. |
| [ and ] | Shorten or lengthen by 10 ms. Hold Shift for 100 ms. |
| G | Fit into the first available gap of at least 50 ms at or after the proposed start. |
| + | Switch between editing and adding. This resets the draft. |
| Delete or Backspace | Preview the phrase without the note. Press again to keep it. At least one note must remain. |
| Space, P, R | Hear one proposed note, the phrase or the original audio in the visible interval. Repeat to stop. |
| Z | For isolated leads, preview on the recorded take. The switch in the editor and the switch in the player are independent. |
| ?, Cmd+K | Search the editor commands. |

A string has room for one note at a time. In lead mode the entire part follows one voice. If two notes collide, use **G**, change the time or choose a different string in a chord. The editor leaves the other notes in place. When you move a pick, Fretline recalculates matches with the reference performance. The tab, pitch CSV and MIDI use the revised times and pitches.

## Pitch and sound

Changing a fret transposes the pitch curve. Changing the duration fits the measured levels and pitch motion to the new length, including gaps in the measurement. A shorter note speeds up its vibrato. Use [Shape pitch](pitch-transfer.md) to adjust the amount. Pitch practice still plays the original pick at its recorded time. It skips inserted notes.

For an isolated lead, the edited recording reads each pluck from its original position. A moved or removed note leaves a gap in the old position. The editor fades the edges over 4 ms. When stretching, it keeps the beginning and end at their original playback speed and blends adjacent cycles inside the note to follow the requested pitch. The waveform outside the edited spans stays in place. An inserted note uses the tab instrument since there is no recorded pluck to move. With chords, use **3** to hear the tab instrument playing the revisions.

An edit can cut off room sound or a pick that falls just outside the detected boundaries. Large changes in length, deep transpositions, missing measurements and overlapping instruments can produce artifacts. The tab and MIDI still follow the requested edits. A saved HTML includes the original recording so you can switch back to it. Undo history lasts only in the open page.
