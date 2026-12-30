# Match a pitch curve

Open a [studio file](../README.md#offline-studio) and choose a note with **J** or **K**. Press **F** to open pitch practice. If the note has fewer than 12 pitch measurements, the studio selects the next usable note, or the last one if playback has ended. The chart starts at the pick. Zero cents is the written pitch. A whole step up is 200 cents.

1. Press **1** to listen to the original passage. If you selected a note in a chord, you will hear the surrounding strings too. The green line follows just the selected note.
2. Press **2** to hear a single synthesized pluck at the written pitch. The dashed gold line shows what disappears when you play straight tab. **S** cycles through full, three-quarter and half speed.
3. Press **N**, then **Space** to start recording. Play one note. Press **Space** to stop, **W** to keep a WAV if you want one, then **T** to compare. You can also press **O** from the chart to open a local file.
4. The gold line now follows your recording. **2** plays your version. **U** switches between your version and straight tab. **Space** pauses or resumes the last selection. **C** saves the displayed comparison as CSV.

**J** and **K** change notes inside practice. The studio remembers the latest reply per note until you close practice with **Esc**. Your tab, edits and playback position stay in place. A saved studio copy excludes the replies. **?** or **Cmd+K** opens the commands for the current view.

## Reading the comparison

The studio runs the [lead tracker](lead.md) on your take and selects the longest note with enough pitch measurements. It aligns detected attacks, leaving both the tuning and the timing after the pick intact. For a bend of similar height, the timing hint compares when each version crosses half of its own rise and release. The pitch must stay across that level for at least four frames. The hint flags differences of 60 ms or more.

The scores use the reference's voiced frames every 10 ms, skipping the first two frames and last frame because the pick and mute often distort the pitch estimate.

| Measure | Interpretation |
| --- | --- |
| Within 20¢ | Fraction of scored reference frames with a reply within 20 cents. A missing reply counts as a miss. |
| Mean abs. error | Average absolute distance in cents where both pitches are present. |
| Coverage | Fraction of scored reference frames with any measured reply. |

The CSV includes all frames, including unscored tails and missing values. A positive difference means the reply was sharp relative to the recording. The score measures imitation of this recording. Two expressive performances can sound equally good and score differently. A missed pick, overlapping strings or an octave error in either transcription can also lower the score.
