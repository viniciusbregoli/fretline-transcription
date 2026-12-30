# Combining two views of a note

The extended model sees 35 frames centered on a prediction. The outer frame centers are 340 ms away, compared with 180 ms for the [temporal model](temporal.md). A longer view can help tell a note ringing under the next chord from a quiet string.

The two models use the same spectrum and 48 channels per layer. The extended network adds a convolution with a time dilation of eight. In its 3 by 3 layers, the incoming signal contributes 0.65 times its value before the activation. On export this contribution goes into the center of each filter. NumPy and the browser can use the same convolution code for all three layouts.

Training also varies the spectral balance in seven bands, shares each change across both spectrum resolutions, and uses 8,000 steps with a peak learning rate of 0.004. The temporal run used 5,400 steps and peaked at 0.005. This comparison combines all those changes. It cannot isolate the contribution of the extra context.

The ensemble averages attack, sustain and string logits from both models. It computes the spectra once, then runs both networks before a single pass through the decoder. The attack threshold stays at 0.875. The two networks together take about 960 KiB in the model file and cost two forward passes. A single temporal model remains available for faster transcription.

## Player 04

The pitch measurements use the earlier tracker. The [chord pitch comparison](chord-pitch.md) holds the decoded notes fixed and measures the newer tracker.

The acoustic networks trained on the same 240 GuitarSet recordings from players 00 through 03. Here each row pools either 30 solos with 2,584 notes or 30 rhythm parts with 7,669 notes. A hit requires the pitch and onset within 50 ms. Tab F1 also checks the string. The end check allows 50 ms or 20% of the reference duration, whichever is larger.

| Part and model | Predictions | Note F1 | Tab F1 | Tab F1 with end |
| --- | ---: | ---: | ---: | ---: |
| Solo, temporal | 2,484 | 89.54% | 89.11% | 82.36% |
| Solo, extended | 2,507 | 89.10% | 88.55% | 82.58% |
| Solo, ensemble | 2,500 | 89.69% | 89.06% | 82.69% |
| Rhythm, temporal | 7,552 | 81.32% | 79.40% | 61.89% |
| Rhythm, extended | 7,653 | 82.21% | 80.29% | 63.96% |
| Rhythm, ensemble | 7,476 | 82.42% | 80.55% | 64.39% |

These rows use the same [GuitarSet calibration](calibration.md). The ensemble matched 4,876 rhythm notes including their ends, compared with 4,710 for the temporal model. The extended model alone matched more ends, 4,900, with 177 more predictions. Its overlap recall was also higher. On 216,846 string frames sounding alongside another string it matched 142,381 within ten cents. The ensemble matched 141,109 and the temporal model matched 139,454.

With [automatic string estimates](calibration.md#estimate-strings-without-a-setup-recording), rhythm tab F1 went from 79.67% to 80.58%. Including ends it went from 62.18% to 64.46%, or 4,732 to 4,881 matches. Solo tab F1 went from 89.11% to 89.06%. Both use the same three example profiles, including one for the GuitarSet instrument.

## Electric performances

The two electric fits also trained on [phrases rendered from P1 and P2 plucks](electric-training.md). Each row pools the same 12 P3 performances, with 1,762 reference events. The amp and direct signals capture the same playing. This measures agreement with the guitar's MIDI pickup, which can miss notes and trigger late. All rows use automatic string estimates.

| Input and model | Predictions | Note F1 | Tab F1 | Tab F1 with end |
| --- | ---: | ---: | ---: | ---: |
| Amp, temporal | 1,410 | 76.67% | 59.14% | 48.55% |
| Amp, extended | 1,368 | 76.17% | 59.49% | 48.88% |
| Amp, ensemble | 1,336 | 77.28% | 59.01% | 49.32% |
| Direct, temporal | 1,446 | 76.93% | 59.48% | 46.88% |
| Direct, extended | 1,413 | 76.54% | 59.09% | 48.38% |
| Direct, ensemble | 1,388 | 77.97% | 61.33% | 50.54% |

The ensemble matched 44 more direct events including their ends. On the amp signal it matched six fewer, with 74 fewer predictions. The largest disagreement was on P3 piece 04. The ensemble matched 35 strings there against 83 for the temporal model. On the direct signal of the same piece, those counts were 93 and 78. Player 04 and P3 informed model selection. GuitarSet player 05 remains reserved.

## Reproduce

Build `runs/temporal.npz` with the [temporal training command](temporal.md) and `runs/temporal-electric.npz` with the [electric training command](electric-training.md). Keep `runs/guitarset.json` and the Guitar-TECHS archives in the locations described there. Choose unused paths for the new fits and exports. Replace `mps` with `cuda` or `cpu` if needed.

```sh
uv run --no-project --python 3.12 --with numpy --with torch python -m fretline.neural_benchmark --train --architecture extended --device mps --steps 8000 --model runs/extended.npz --profile runs/guitarset.json --pitch
uv run --no-project --python 3.12 --with numpy --with torch --with scipy python -m fretline.neural_benchmark --train --architecture extended --device mps --steps 8000 --electric data/techs --model runs/extended-electric.npz --profile runs/guitarset.json --pitch
for kind in acoustic electric
do
  suffix=""
  if [ "$kind" = electric ]; then suffix="-electric"; fi
  uv run --no-project --python 3.12 --with numpy --with scipy python -m fretline.profiles --model "runs/temporal$suffix.npz" --techs data/techs --profile runs/guitarset.json --output "runs/auto-$kind.npz"
  uv run --no-project --python 3.12 --with numpy python -m fretline.ensemble "runs/auto-$kind.npz" "runs/extended$suffix.npz" --output "runs/ensemble-$kind.npz"
done
uv run --no-project --python 3.12 --with numpy python -m fretline.neural_benchmark --model runs/ensemble-acoustic.npz --profile runs/guitarset.json --pitch
uv run --no-project --python 3.12 --with numpy python -m fretline.neural_benchmark --model runs/ensemble-acoustic.npz --pitch
uv run --no-project --python 3.12 --with numpy --with scipy --with mido python -m fretline.electric_benchmark --model runs/ensemble-electric.npz
```

If a temporal model already has its string profiles, skip the corresponding `fretline.profiles` command. For an extended-only electric comparison, repeat that command on `runs/extended-electric.npz` with a new output path and pass it to `fretline.electric_benchmark`. The combination step carries over the profiles and records the union of training players. It rejects conflicting profile sets or a model that already contains two networks. An ensemble works as a single `--neural-model` file in the CLI or studio.
