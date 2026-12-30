# Following the release of a string

A guitarist can mute a low note while a higher string keeps ringing. The temporal model listens to 19 spectral frames around each prediction, compared with nine in the compact model. At a 20 ms hop, that puts the outer frame centers 180 ms before and after the decision. The spectra themselves use 40 and 128 ms windows.

The input includes more competing fundamentals and their upper partials. Five convolutional layers look one, one, two, four and one frame away respectively, with 48 channels per layer. An extra output learns the timing of releases. Only the eight outputs used for transcription go into the saved model. The decoder stops a note after two quiet frames or when its string is picked again. A sustained bend can extend the note.

## Reproduce the comparison

Start with the [GuitarSet archives](https://zenodo.org/records/3371780) and the [six string coefficients](calibration.md) measured on players 00 through 03. The commands here use an Apple GPU. Choose `--device cpu` or `--device cuda` as appropriate. Training writes the chosen model path. Use separate paths for runs you want to keep.

```sh
uv run --no-project --python 3.12 --with numpy --with torch python -m fretline.neural_benchmark --train --architecture temporal --steps 5400 --device mps --model runs/temporal.npz --profile runs/guitarset.json --pitch
uv run --no-project --python 3.12 --with numpy python -m fretline.neural_benchmark --model runs/temporal.npz --pitch
uv run --no-project --python 3.12 --with numpy --with wasmtime python -m fretline.player --studio --guitarset '04_Rock1-90-C#' --neural-model runs/temporal.npz --profile runs/guitarset.json --output runs/rock-temporal.html
```

The first command fits and scores the calibrated configuration. The second scores the same network without the profile. The third builds a portable player with both parts. The profile applies to the two GuitarSet performances. To measure your own strings for new recordings, press **I** in the studio.

Choose `--architecture` only for training. Inference reads the layout from the model file. Older files without a layout still load as compact models. The compact layout remains the default for training and uses less memory and computation at inference. Neither model requires PyTorch after export.

## Player 04

Each row pools 30 microphone recordings. The compact network ran for 4,500 steps and the temporal network for 5,400. Both were trained on 120 solos and 120 rhythm parts from players 00 through 03. These comparisons include changes to the spectral inputs, training objective and number of steps. They cannot attribute the gains to any one of those changes. Player 04 guided model selection. Player 05 remains reserved.

A note match requires the pitch and an onset within 50 ms. Tab also requires the correct string and fret. The end check allows the larger of 50 ms or 20% of the reference duration. Both calibrated networks use the same profile.

| Part and model | Predictions | Note F1 | Tab F1 | Tab F1 with end |
| --- | ---: | ---: | ---: | ---: |
| Solo, compact with profile | 2,511 | 88.36% | 88.05% | 79.88% |
| Solo, temporal alone | 2,484 | 89.54% | 82.87% | 76.36% |
| Solo, temporal with profile | 2,484 | 89.54% | 89.11% | 82.36% |
| Rhythm, compact with profile | 7,726 | 77.99% | 75.97% | 54.63% |
| Rhythm, temporal alone | 7,552 | 81.32% | 76.37% | 59.23% |
| Rhythm, temporal with profile | 7,552 | 81.32% | 79.40% | 61.89% |

The calibrated temporal model matched 2,258 of 2,584 solo notes and 6,043 of 7,669 rhythm notes to the correct string. The rhythm model made 174 fewer predictions while matching 195 more notes than the calibrated compact model. Requiring the right end time kept 4,710 rhythm matches.

At each 10 ms frame with at least two annotated strings, count how often the pitch on the correct string is within 10 cents. The calibrated temporal rhythm model matched 139,454 out of 216,846 string frames (64.31%). Holding its frets at equal temperament matched 69,566 (32.08%). This is recall. Counting extra predictions as well, pitch F1 within 10 cents across all rhythm frames was 64.68%.

The profile measures a shared instrument. These numbers do not establish accuracy on a new guitar. On another instrument, measure its open strings or leave the profile out.
