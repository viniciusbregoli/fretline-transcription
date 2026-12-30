"""NumPy inference for the guitar note network."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .spectrum import PITCHES, partial_indices

POSITION = np.linspace(-1, 1, len(PITCHES), dtype=np.float32)


@dataclass(frozen=True)
class Layout:
    width: int
    partials: np.ndarray
    # Time spacing of the three rows of each 3x3 kernel. Zero denotes a 1x1 layer.
    dilation: tuple[int, ...]

    @property
    def kernels(self):
        return tuple(3 if d else 1 for d in self.dilation)


PARTIALS = partial_indices()
EXTENDED_PARTIALS = partial_indices(extended=True)
LAYOUTS = {
    "compact": Layout(32, PARTIALS, (0, 1, 1, 1, 1, 0)),
    "temporal": Layout(48, EXTENDED_PARTIALS, (0, 1, 1, 2, 4, 1, 0)),
    "extended": Layout(48, EXTENDED_PARTIALS, (0, 1, 1, 2, 4, 8, 1, 0)),
}
KERNELS = LAYOUTS["compact"].kernels


@dataclass(frozen=True)
class Network:
    layers: list
    architecture: str = "compact"
    string_profiles: np.ndarray | None = None
    second: "Network | None" = None


def unpack(model):
    # Early callers also pass the compact model's raw (weights, bias) pairs.
    if not isinstance(model, Network):
        model = Network(model)
    return model.layers, LAYOUTS[model.architecture]


def load_layers(data, prefix=""):
    name = str(data.get(prefix + "architecture", "compact"))
    if name not in LAYOUTS:
        raise ValueError(f"Unknown network architecture: {name}")
    layout = LAYOUTS[name]
    try:
        layers = [(data[f"{prefix}weight{i}"], data[f"{prefix}bias{i}"]) for i in range(len(layout.kernels))]
    except KeyError as error:
        raise ValueError("Missing network layer") from error
    channels = layout.partials.shape[1] + 1
    for size, (weight, bias) in zip(layout.kernels, layers, strict=True):
        if bias.ndim != 1 or not len(bias) or weight.shape != (size, size, channels, len(bias)):
            raise ValueError("Unexpected network dimensions")
        channels = len(bias)
    if channels != 8:
        raise ValueError("Expected attack, sustain and six string scores")
    return layers, name


def load_model(path: Path):
    with np.load(path, allow_pickle=False) as data:
        profiles = data.get("string_profiles")
        if profiles is not None:
            if (profiles.ndim != 2 or profiles.shape[0] < 2 or profiles.shape[1] != 6
                    or profiles.dtype.kind not in "fiu" or not ((profiles > 0) & (profiles < 100)).all()):
                raise ValueError("Expected two or more string profiles with six positive coefficients each")
        second = Network(*load_layers(data, "second_")) if "second_architecture" in data else None
        return Network(*load_layers(data), profiles, second)


def predict(features, model):
    """Return attack, sustain and string logits indexed by frame and MIDI minus 40."""
    output = np.empty((len(features), len(PITCHES), 8), dtype=np.float32)
    layers, layout = unpack(model)
    context = sum(layout.dilation)
    for start in range(0, len(features), 128):
        stop = min(start + 128, len(features))
        left = max(0, start - context)
        batch = features[left:stop + context]
        x = np.empty((len(batch), len(PITCHES), layout.partials.shape[1] + 1), dtype=np.float32)
        x[:, :, :-1] = batch[:, layout.partials] / 3
        x[:, :, -1] = POSITION
        for i, (kernel, bias) in enumerate(layers):
            d = layout.dilation[i]
            if d:
                padded = np.pad(x, ((d, d), (1, 1), (0, 0)))
                windows = np.lib.stride_tricks.sliding_window_view(padded, (2 * d + 1, 3), axis=(0, 1))
                x = windows[..., ::d, :].transpose(0, 1, 3, 4, 2)
            x = x.reshape(len(batch) * len(PITCHES), -1) @ kernel.reshape(-1, len(bias))
            x = x.reshape(len(batch), len(PITCHES), -1)
            x += bias
            if i < len(layers) - 1:
                np.maximum(x, 0, out=x)
        # Keep the overlap for context only. Predictions meet exactly at batch boundaries.
        output[start:stop] = x[start-left:stop-left]
    if isinstance(model, Network) and model.second is not None:
        # Combine the evidence before the decoder commits to picks and strings.
        output += predict(features, model.second)
        output *= 0.5
    return output
