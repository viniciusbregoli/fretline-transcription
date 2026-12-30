"""Estimate string likelihoods when several calibrated instruments are available."""

import numpy as np

from .fingering import OPEN
from .inharmonicity import agreement, pair_measurements

# One set of six strings can be lighter or heavier than its closest example.
SCALES = np.exp2(np.linspace(-0.5, 0.5, 7))


def probabilities(logits, axis):
    weights = np.exp(logits - np.max(logits, axis=axis, keepdims=True))
    return weights / weights.sum(axis=axis, keepdims=True)


def profile_weights(votes, pitches):
    """Prefer a consistent set of strings when many plucks support the same set."""
    fret = pitches[:, None] - OPEN
    legal = (fret >= 0) & (fret <= 22)
    support = np.max(votes * legal[:, None, None, :], axis=3)
    # With little evidence, prefer the measured gauge of each instrument.
    penalty = 0.25 * (np.arange(len(SCALES)) - len(SCALES) // 2) ** 2
    evidence = support.sum(axis=0) - penalty
    winners = np.sort(evidence.max(axis=1))
    # Compare the winning margin to the evidence lost by requiring one
    # instrument to explain the full recording.
    independent = support.max(axis=(1, 2)).sum()
    confidence = min(1.0, (winners[-1] - winners[-2]) / max(1.0, independent - winners[-1]))
    return probabilities(2 * evidence, axis=None), confidence


def combine(votes, pitches):
    weights, confidence = profile_weights(votes, pitches)
    shared = np.einsum("npks,pk->ns", votes, weights)
    local = votes.max(axis=(1, 2))
    return confidence * probabilities(12 * shared, 1) + (1 - confidence) * probabilities(12 * local, 1)


def profile_votes(samples, frames, pitches, examples):
    slopes = examples[:, None, :] * SCALES[None, :, None]
    votes = np.empty((len(frames), *slopes.shape))
    offset = 0
    for pairs in pair_measurements(samples, frames, pitches):
        count = len(pairs[0])
        batch = votes[offset:offset + count].reshape(count, -1)
        for column, value in enumerate(slopes.ravel()):
            batch[:, column] = agreement(pairs, value)
        offset += count
    return votes


def string_probabilities(samples, frames, pitches, examples):
    if not len(frames):
        return np.empty((0, 6))
    return combine(profile_votes(samples, frames, pitches, examples), pitches)
