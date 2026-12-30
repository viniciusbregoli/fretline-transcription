# Guitar studies in one file

Open the HTML in a browser. Press **0** to preview the second note’s vibrato over the first bend, played on the recorded guitar. Compare **1** and **2**. Press **Enter** to keep the change or **Esc** to discard the preview. After applying, press **0** again to loop the edit. Compare the original with **1** and the new take with **3**. **Cmd+Z** undoes the change.

Press **/** to see the library. Pick a number, use **J** and **K** with **Enter**, or search with **Cmd+K**. **?** shows the commands available where you are. Use **Ctrl** in place of **Cmd** on Windows and Linux.

| Key in library | Study | Try this |
| --- | --- | --- |
| 1 | Bends and vibrato | Press **X** to [edit the pitch](pitch-transfer.md) yourself. **F** compares a note with your playing. |
| 2 | Bending into unison | **0** loops a [double stop](double-stops.md) at half speed. **4** and **5** isolate each string in the rendered tab. **R** compares the two transcriptions. |
| 3 | From the twelfth fret | **R** swaps the [two models’ tabs](electric-training.md#hear-both-transcriptions) over the same recording. **D** visits a disagreement with the MIDI pickup. |
| 4 | Rock in C# | **0** plays both guitars. **R** switches the tab from the solo to the chords. |
| 5 | Bossa nova in G | **4** leaves the solo playing so you can play the rhythm part. **V** brings both back. |
| 6 (optional) | Two notes, four ways | **0** starts [a blind listening round](two-notes.md). **R** compares string calibration. |

The first three recordings are from [Guitar-TECHS](https://zenodo.org/records/14963133). Studies 4 and 5 use both parts from player 04 of [GuitarSet](https://zenodo.org/records/3371780). These studies use the model’s own predictions. The bends, strings and matches can change after retraining. The player only offers a bend loop or vibrato transfer when it detects the motion.

## Bring in a guitar

Press **O** for a recording with chords, **G** for an isolated lead, or **U** for a bend over a ringing string. **N** records a take. In the file or recorder dialog, **A** switches the model between acoustic and electric. Dragging audio onto the page starts transcription immediately with the current model in chord mode. The two GuitarSet studies select the acoustic model and the others select electric. A six-string calibration from **I** applies to future imports with either model. Clear it when changing instruments.

To borrow a pitch curve from a different take, press **X** on the donor, **C** to copy and **Esc**. Switch recordings with **/**. Choose the destination note, then press **X** and **V**. If the source has a suitable vibrato, **A** repeats its measured cycle over the existing curve. Listen before applying. The clipboard stays in this tab.

Switching pieces pauses playback. Each piece keeps its current part, playback position, loop, speed and edits. Undo and redo stay separate for each tab. Local recordings and edits last until you close or reload the page. Save each piece you want to keep with **Cmd+S**. The saved file opens as a single-piece studio with the current model, instrument and any companion part. It omits the rest of the library and the undo history.

## Build the library

To include the sixth study, add `--egipt data/EG-IPT.zip` to the command below. The [listening exercise](two-notes.md) also runs on its own.

Keep both [GuitarSet archives](../README.md) in `data`. Put the P1 and P2 technique archives and P3 music archive in `data/techs`. Build the [electric instrument](electric.md#build-the-instrument) and the [compact model](../README.md#play-chords-and-follow-individual-strings). Fit [temporal](temporal.md) and [electric](electric-training.md) models. Attach [string profiles](calibration.md#estimate-strings-without-a-setup-recording) to each, using `runs/auto-acoustic.npz` and `runs/auto-electric.npz` for the output paths.

```sh
uv run --no-project --python 3.12 --with numpy --with scipy --with mido --with wasmtime python -m fretline.library --output runs/studio.html
```

Pass `--acoustic` and `--electric` to try other model files. Use `--compact` for the earlier comparison model and `--samples` for the instrument. The builder requires a new output path. The finished file runs offline.
