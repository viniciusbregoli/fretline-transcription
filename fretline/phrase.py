"""Reconsider attacks using the surrounding pitch curve, then choose a fingering."""

from dataclasses import dataclass
from itertools import groupby

import numpy as np

from .audio import detect, features, spectral_flux
from .fingering import assign_frets
from .pitch import track_pitch


@dataclass
class Forest:
    roots: np.ndarray
    feature: np.ndarray
    threshold: np.ndarray
    left: np.ndarray
    right: np.ndarray
    probabilities: np.ndarray

    def predict(self, rows):
        """Traverse all trees in parallel without loading executable model objects."""
        rows = np.asarray(rows, dtype=np.float32)
        index = np.arange(len(rows))[:, None]
        nodes = np.broadcast_to(self.roots, (len(rows), len(self.roots)))
        for _ in range(65):
            leaves = self.left[nodes] == -1
            if leaves.all():
                return self.probabilities[nodes].mean(axis=1)
            values = rows[index, np.maximum(0, self.feature[nodes])]
            children = np.where(values <= self.threshold[nodes], self.left[nodes], self.right[nodes])
            nodes = np.where(leaves, nodes, children)
        raise ValueError("Tree exceeds the maximum depth")


def load_model(path):
    with np.load(path, allow_pickle=False) as data:
        return tuple(Forest(**{key: data[f"{name}_{key}"] for key in Forest.__annotations__})
                     for name in ("attack", "string"))


def dynamics(samples, rate, count):
    hop = round(rate * 0.01)
    size = hop * 4
    padded = np.pad(samples, (size // 2, size))
    windows = np.lib.stride_tricks.sliding_window_view(padded, size)[::hop][:count]
    flux = spectral_flux(windows)
    power = np.empty(count)
    for start in range(0, count, 256):
        batch = windows[start:start + 256]
        power[start:start + len(batch)] = np.log(np.mean(batch ** 2, axis=1) + 1e-10)
    return flux / max(np.percentile(flux, 99), 1e-8), power - np.percentile(power, 95)


def proposals(samples, rate, events, frames):
    """Offer the attack pitch and the start, middle and end estimates from its sustain."""
    if not events:
        return
    hop = round(rate * 0.01)
    flux, power = dynamics(samples, rate, len(frames))
    midi = np.array([69 + 12 * np.log2(p.hz / 440) if p.hz else -1 for p in frames])
    strength = np.array([p.periodicity for p in frames])
    for i, (t, attack) in enumerate(events):
        k = round(t * rate / hop)
        previous = t - events[i - 1][0] if i else 1
        gap = events[i + 1][0] - t if i + 1 < len(events) else 1
        before = np.arange(k - 6, k - 1).clip(0, len(frames) - 1)
        after = np.arange(k + 2, k + min(10, max(5, round(gap * 100)))).clip(0, len(frames) - 1)
        near = np.arange(k - 3, k + 4).clip(0, len(frames) - 1)
        context = [flux[k], flux[before].mean(), flux[after].mean(),
                   power[before].mean(), power[after].mean(), power[after].mean() - power[before].mean(),
                   strength[near].min(), strength[before].mean(), strength[after].mean(), previous, gap]
        options = {attack, round(np.median(midi[after])), round(midi[after[0]]), round(midi[after[-1]])}
        for pitch in sorted(options):
            if not 40 <= pitch <= 86:
                continue
            pre = np.abs(midi[before] - pitch)
            post = np.abs(midi[after] - pitch)
            a, b = np.mean(pre < 0.6), np.mean(post < 0.6)
            motion = [pitch == attack, abs(pitch - attack), np.median(pre), np.median(post), post.min(), b, a, b - a]
            x = features(samples, rate, t, pitch)
            yield (t, pitch), np.r_[context, motion, x[1], x[3:11]], x


def decode(samples, rate, model):
    attacks, strings = model
    events = detect(samples, rate)
    frames = list(track_pitch(samples, rate, events))
    candidates = list(proposals(samples, rate, events, frames))
    if not candidates:
        return []
    probability = attacks.predict([row for _, row, _ in candidates])[:, 1]
    kept = []
    for _, group in groupby(range(len(candidates)), key=lambda i: candidates[i][0][0]):
        best = max(group, key=probability.__getitem__)
        if probability[best] >= 0.45:
            kept.append(candidates[best])
    if not kept:
        return []
    scores = strings.predict([x for _, _, x in kept])
    return assign_frets([event for event, _, _ in kept], scores, acoustic_weight=0.75)
