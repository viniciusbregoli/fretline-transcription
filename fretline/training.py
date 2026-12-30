"""Training and export for the guitar network. PyTorch is optional at inference."""

import sys

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from .network import LAYOUTS, POSITION, Network, predict


class ResidualBlock(nn.Sequential):
    scale = 0.65

    def forward(self, x):
        convolve, normalize, activate, dropout = self
        return dropout(activate(normalize(convolve(x)) + self.scale * x))


class GuitarNetwork(nn.Module):
    def __init__(self, architecture="compact"):
        super().__init__()
        self.architecture = architecture
        layout = LAYOUTS[architecture]
        self.register_buffer("partials", torch.from_numpy(layout.partials.ravel()))
        self.register_buffer("position", torch.from_numpy(POSITION).view(1, 1, 1, -1))
        self.blocks = nn.ModuleList()
        channels = layout.partials.shape[1] + 1
        for size, d in zip(layout.kernels[:-1], layout.dilation[:-1], strict=True):
            block = ResidualBlock if architecture == "extended" and size == 3 else nn.Sequential
            self.blocks.append(block(
                nn.Conv2d(channels, layout.width, size, padding=(d, size // 2),
                          dilation=(max(1, d), 1), bias=False),
                nn.BatchNorm2d(layout.width), nn.ReLU(), nn.Dropout2d(0.05 if size == 3 else 0),
            ))
            channels = layout.width
        self.output = nn.Conv2d(channels, 8 if architecture == "compact" else 9, 1)

    def forward(self, x):
        batch, time, _ = x.shape
        harmonics = (x / 3).index_select(2, self.partials).view(batch, time, len(POSITION), -1)
        x = torch.cat((harmonics.permute(0, 3, 1, 2), self.position.expand(batch, 1, time, -1)), 1)
        for block in self.blocks:
            x = block(x)
        return self.output(x).permute(0, 2, 3, 1)

    def export(self, example):
        self.cpu().eval()
        with torch.no_grad():
            conv = [torch.nn.utils.fusion.fuse_conv_bn_eval(b[0], b[1]) for b in self.blocks]
            for block, layer in zip(self.blocks, conv, strict=True):
                if isinstance(block, ResidualBlock):
                    # The center tap is at the current time and pitch even with dilation.
                    layer.weight[:, :, 1, 1] += block.scale * torch.eye(layer.in_channels)
            layers = [(c.weight.permute(2, 3, 1, 0).contiguous().numpy(), c.bias.numpy()) for c in conv]
            # The release target shapes the hidden layers during training. The
            # decoder still uses the sustain output and eight-channel format.
            layers.append((self.output.weight[:8].permute(2, 3, 1, 0).contiguous().numpy(),
                           self.output.bias[:8].numpy()))
            expected = self(example[None])[0, ..., :8].numpy()
        model = Network(layers, self.architecture)
        np.testing.assert_allclose(predict(example.numpy(), model), expected, atol=1e-4)
        arrays = {f"{name}{i}": value for i, layer in enumerate(layers)
                  for name, value in zip(("weight", "bias"), layer, strict=True)}
        return dict(architecture=self.architecture, **arrays)


def loss(logits, target):
    # Positive frames are much rarer for attacks than for the ringing string.
    releases = logits.shape[-1] == 9
    scores, truth = logits[..., :2], target[..., :2]
    if releases:
        scores = torch.cat([scores, logits[..., 8:9]], dim=-1)
        truth = torch.cat([truth, target[..., 8:9]], dim=-1)
    weight = logits.new_tensor([20., 4., 12.] if releases else [20., 4.])
    detection = (F.softplus(-scores) * truth * weight + F.softplus(scores) * (1 - truth)).mean((0, 1, 2))
    strings = -(F.log_softmax(logits[..., 2:8], dim=-1) * target[..., 2:8]).sum(-1).mean()
    if releases:
        return detection[0] + detection[1] + 0.5 * detection[2] + 1.5 * strings
    return detection.sum() + 4 * strings


def pack(recordings, length, *, dtype=torch.float32):
    tracks, starts = [], []
    for features, labels in recordings:
        if len(features) >= length:
            starts.append(len(features) - length + 1)
            tracks.append((torch.from_numpy(features).to(dtype), torch.from_numpy(labels).to(dtype)))
    if not starts:
        raise ValueError("No recordings long enough for training")
    return tracks, np.cumsum([0, *starts])


def equalize(x):
    """Vary the recording's spectral balance while keeping silent bins silent."""
    bands = torch.randn(len(x), 1, 7) * 0.35
    # Both resolutions hear the same EQ. Attenuate the change near log(1 + 0).
    curve = F.interpolate(bands, size=x.shape[-1] // 2, mode="linear", align_corners=True)
    return (x + (1 - torch.exp(-x)) * curve.repeat(1, 1, 2)).relu()


def fit(recordings, path, device, steps, players, *, architecture="compact"):
    torch.manual_seed(7)
    rng = np.random.default_rng(7)
    length, batch = 128, 8
    # The full cached training set is larger than the network. Store temporal
    # crops in half precision and do all training math in single precision.
    storage = torch.float32 if architecture == "compact" else torch.float16
    tracks, bounds = pack(recordings, length, dtype=storage)
    model = GuitarNetwork(architecture).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    extended = architecture == "extended"
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 0.004 if extended else 0.005,
                                                   total_steps=steps, pct_start=0.075 if extended else 0.08)
    for step in range(1, steps + 1):
        # Sample uniformly over legal starts without joining two recordings.
        indices = rng.integers(bounds[-1], size=batch)
        files = np.searchsorted(bounds, indices, side="right") - 1
        crops = list(zip(files, indices - bounds[files], strict=True))
        inputs = torch.stack([tracks[f][0][i:i + length] for f, i in crops]).float()
        inputs *= torch.rand(batch, 1, 1) * 0.5 + 0.75
        if extended:
            inputs = equalize(inputs)
        labels = torch.stack([tracks[f][1][i:i + length] for f, i in crops]).float()
        cost = loss(model(inputs.to(device)), labels.to(device))
        optimizer.zero_grad()
        cost.backward()
        optimizer.step()
        schedule.step()
        if step % 250 == 0 or step == steps:
            print(f"Step {step}/{steps}, loss {cost.item():.4f}", file=sys.stderr, flush=True)
    arrays = model.export(tracks[0][0][:256].float())
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("wb") as output:
        np.savez(output, training_players=sorted(players), **arrays)
