"""NumPy inference for the guitar note network."""

from pathlib import Path

import numpy as np

from .spectrum import PITCHES, partial_indices

# Four padded 3x3 layers connect each prediction to a nine-frame neighborhood.
KERNELS = (1, 3, 3, 3, 3, 1)
PARTIALS = partial_indices()
POSITION = np.linspace(-1, 1, len(PITCHES), dtype=np.float32)


def load_model(path: Path):
    with np.load(path, allow_pickle=False) as data:
        layers = [(data[f"weight{i}"], data[f"bias{i}"]) for i in range(len(KERNELS))]
    channels = PARTIALS.shape[1] + 1
    for size, (weight, bias) in zip(KERNELS, layers, strict=True):
        if bias.ndim != 1 or weight.shape != (size, size, channels, len(bias)):
            raise ValueError("Unexpected network dimensions")
        channels = len(bias)
    if channels != 8:
        raise ValueError("Expected attack, sustain and six string scores")
    return layers


def predict(features, layers):
    """Return attack, sustain and string logits indexed by frame and MIDI minus 40."""
    output = np.empty((len(features), len(PITCHES), 8), dtype=np.float32)
    context = sum(k // 2 for k in KERNELS)
    for start in range(0, len(features), 128):
        stop = min(start + 128, len(features))
        left = max(0, start - context)
        batch = features[left:stop + context]
        x = np.empty((len(batch), len(PITCHES), PARTIALS.shape[1] + 1), dtype=np.float32)
        x[:, :, :-1] = batch[:, PARTIALS] / 3
        x[:, :, -1] = POSITION
        for i, (kernel, bias) in enumerate(layers):
            size = kernel.shape[0]
            if size == 3:
                padded = np.pad(x, ((1, 1), (1, 1), (0, 0)))
                neighborhoods = np.lib.stride_tricks.sliding_window_view(padded, (3, 3), axis=(0, 1))
                x = neighborhoods.transpose(0, 1, 3, 4, 2)
            x = x.reshape(len(batch) * len(PITCHES), -1) @ kernel.reshape(-1, len(bias))
            x = x.reshape(len(batch), len(PITCHES), -1)
            x += bias
            if i < len(layers) - 1:
                np.maximum(x, 0, out=x)
        # Keep the overlap for context only. Predictions meet exactly at batch boundaries.
        output[start:stop] = x[start-left:stop-left]
    return output
