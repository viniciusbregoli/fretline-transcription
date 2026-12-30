# Put your vibrato on another note

In the [five-note study](electric.md), the first note bends and releases. The second has vibrato. Try adding the second note's vibrato to the first.

1. Press **Home** and **X**. The editor opens on the first note. **K** moves to the second.
2. Press **C** to copy its pitch, **J** to go back to the first note and **V** to preview the copy. The original bend is gray. The new curve is green.
3. Press **A** to keep the bend and layer the vibrato on it. Press **L** to loop. Compare **1** and **2** to hear the note before and after.
4. Change the depth with the slider. Use **−** and **+** for steps of five or focus the slider and use the arrow keys for individual steps.
5. Press **Enter** to apply. **Esc** closes the editor without applying. Leaving a note with **J** or **K** discards the current preview. **?** or **Cmd+K** shows the commands for the editor.

Back in the player, **1** plays the recording, **2** plays the frets at fixed pitches and **3** plays the edited tab. Use **Cmd+Z** and **Cmd+Shift+Z** to undo and redo pitch and string edits together. **M** exports the edited MIDI. **C** exports pitch CSV. With the sampled instrument, **W** exports WAV. Choose **3** first to include pitch movement.

## Use your own playing

In a studio, select a note and open [pitch practice](practice.md) with **F**. Play one sustained note with **N** or load a recording with **O**. You can play at a different fret. After the pitch comparison, press **X** to try your movement on the selected note. Press **Enter** to apply it or **Esc** to return to practice. Practice continues to compare your take against the original measurement.

**C** in the editor also copies a preview. The copy stays in this tab when opening a new recording. It contains the curve, starting pitch and motion estimates. **Cmd+S** in the player saves the current recording, the edited tab and its original measurements, excluding the clipboard and practice audio. Applying a transfer does include the transferred pitch in the tab. To restore a saved edit, reopen the note with **X**, press **M** for the measured curve, then **Enter**.

## Retune the recorded guitar

Use **G** in a studio to open one guitar playing a single line, or use the five-note study. Press **Z** in the player. With no edits, the first switch straightens the notes. Once you have applied an edit, switching from the recording selects the edited take.

| Key | What you hear with retuning on |
| --- | --- |
| **1** | The original recording |
| **2** | Each measured note held at its nominal pitch |
| **3** | The recording with only the applied edits |
| **W** | Save the straightened take if **2** is selected, otherwise the edited take |
| **Z** | Return to the tab instrument |

Try a smaller bend with **X**, **H**, **2**. **1** and **2** in the editor compare one note before and after the change. The editor starts with the sound selected in the player. Its own **Z** only changes the preview. **Enter** applies the curve, then **3** in the player lets you hear the result in context. Undo or restore the original pitch at any time.

The editor measures how far the desired pitch has moved ahead of the recording in cycles. It reads the original sound at that phase in two adjacent cycles and crossfades between them. The note keeps its duration. The first 12 ms of each voiced stretch and the last 5 ms stay dry, with short fades into and out of the shift. Gaps without a pitch estimate and voiced stretches shorter than five frames stay untouched. Very short bends may only move partway to the requested pitch.

The pitch estimate drives both channels. A 16-bit PCM WAV imported in the studio keeps its rate and mono or stereo layout. Other supported formats use the browser's decoder at 48 kHz for playback and export. Inputs with more than two channels are averaged to mono. Transcription still uses mono at 16 kHz. A player built by the Python CLI embeds mono audio, as does a take recorded by the studio microphone. WAV output uses 16-bit PCM. A saved HTML keeps the original audio and the tab edits. Reopen it and press **Z** to hear the retuned version again.

Retuning shifts everything in that span of audio. Chords, a backing track, heavy reverb and pitch tracking errors can cause audible artifacts. Use the tab instrument to hear one string of a chord in isolation. Changing a string or fret assignment changes the tab instrument's tone. The recorded sound keeps the tone of the original string.

## What changes

The destination keeps its string and fret, pick and release times, and playing level. Both previews use the same playback instrument. Neither changes the original recording.

- **V** transfers the pitch relative to the donor fret. The editor fits the curve to the destination's duration. Fitting four seconds into two doubles the vibrato rate. Source gaps stay unmeasured. The editor prevents transfers that would exceed the 10 ms grid's sampling limit.
- **A** keeps the destination curve and repeats one cycle from the donor at its measured rate. Fretline subtracts a local average to remove slow drift and looks for a cycle between upward zero crossings near the estimated period. A short fade softens the edges. The repeated cycle preserves asymmetry in the player's motion, but loses changes between cycles. The option needs a usable cycle and a destination long enough for two cycles without detected vibrato.
- The slider scales pitch offsets in the preview. On a detected bend, **H** and **W** set the estimated height to a half or whole step. The height is a summary of the bend, so individual frames can exceed it. For a copied bend with vibrato, the slider scales both together. In layer mode it only changes the added vibrato.
- **0** flattens the curve or removes the added layer. **M** restores the original measurement. If a proposed change moves more than four semitones from the fret, reduce the amount before applying. The MIDI pitch wheel uses that range on each string.

Edited motion labels describe the transformation. They are estimates. A pitch curve alone cannot tell whether the player bent the string, slid up the neck or used a tremolo arm.
