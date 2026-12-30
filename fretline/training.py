"""Training and export for the guitar network. PyTorch is optional at inference."""

import sys

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from .network import KERNELS, PARTIALS, POSITION, predict


class GuitarNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("partials", torch.from_numpy(PARTIALS.ravel()))
        self.register_buffer("position", torch.from_numpy(POSITION).view(1, 1, 1, -1))
        self.blocks = nn.ModuleList()
        channels = PARTIALS.shape[1] + 1
        for size in KERNELS[:-1]:
            self.blocks.append(nn.Sequential(
                nn.Conv2d(channels, 32, size, padding=size // 2, bias=False),
                nn.BatchNorm2d(32), nn.ReLU(), nn.Dropout2d(0.05 if size == 3 else 0),
            ))
            channels = 32
        self.output = nn.Conv2d(channels, 8, KERNELS[-1])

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
            layers = [(c.weight.permute(2, 3, 1, 0).contiguous().numpy(), c.bias.numpy())
                      for c in [*conv, self.output]]
            expected = self(example[None])[0].numpy()
        np.testing.assert_allclose(predict(example.numpy(), layers), expected, atol=1e-4)
        return {f"{name}{i}": value for i, layer in enumerate(layers)
                for name, value in zip(("weight", "bias"), layer, strict=True)}


def loss(logits, target):
    # Positive frames are much rarer for attacks than for the ringing string.
    scores, truth = logits[..., :2], target[..., :2]
    weight = logits.new_tensor([20., 4.])
    detection = (F.softplus(-scores) * truth * weight + F.softplus(scores) * (1 - truth)).mean((0, 1, 2))
    strings = -(F.log_softmax(logits[..., 2:], dim=-1) * target[..., 2:]).sum(-1).mean()
    return detection.sum() + 4 * strings


def pack(recordings, length):
    tracks, starts = [], []
    for features, labels in recordings:
        if len(features) >= length:
            starts.append(len(features) - length + 1)
            tracks.append((torch.from_numpy(features), torch.from_numpy(labels)))
    if not starts:
        raise ValueError("No recordings long enough for training")
    return tracks, np.cumsum([0, *starts])


def fit(recordings, path, device, steps, players):
    torch.manual_seed(7)
    rng = np.random.default_rng(7)
    length, batch = 128, 8
    tracks, bounds = pack(recordings, length)
    model = GuitarNetwork().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 0.005, total_steps=steps, pct_start=0.08)
    for step in range(1, steps + 1):
        # Sample uniformly over legal starts without joining two recordings.
        indices = rng.integers(bounds[-1], size=batch)
        files = np.searchsorted(bounds, indices, side="right") - 1
        crops = list(zip(files, indices - bounds[files], strict=True))
        inputs = torch.stack([tracks[f][0][i:i + length] for f, i in crops])
        inputs *= torch.rand(batch, 1, 1) * 0.5 + 0.75
        labels = torch.stack([tracks[f][1][i:i + length] for f, i in crops])
        cost = loss(model(inputs.to(device)), labels.to(device))
        optimizer.zero_grad()
        cost.backward()
        optimizer.step()
        schedule.step()
        if step % 250 == 0 or step == steps:
            print(f"Step {step}/{steps}, loss {cost.item():.4f}", file=sys.stderr, flush=True)
    arrays = model.export(tracks[0][0][:256])
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("wb") as output:
        np.savez(output, training_players=sorted(players), **arrays)
