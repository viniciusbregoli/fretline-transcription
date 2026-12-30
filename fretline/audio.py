"""Estimate a melody from audio, then rank playable strings for each note."""

import wave

import numpy as np

from .fingering import OPEN, Note, assign_frets

PITCHES = np.arange(40, 87)


def read_audio(source):
    with wave.open(source, "rb") as audio:
        if audio.getsampwidth() != 2 or audio.getframerate() < 16000:
            raise ValueError("Use a 16-bit PCM WAV at 16 kHz or higher")
        samples = np.frombuffer(audio.readframes(audio.getnframes()), dtype="<i2")
        return samples.reshape(-1, audio.getnchannels()).mean(axis=1) / 32768, audio.getframerate()


def candidates(midi):
    frets = midi - OPEN
    return np.flatnonzero((frets >= 0) & (frets <= 22)) + 1


def lowest(midi):
    return int(candidates(midi)[0])


def harmonics(midi, bins, rate):
    hz = 440 * 2 ** ((np.asarray(midi) - 69) / 12)
    return np.rint(hz[..., None] * np.arange(1, 9) * bins / rate).astype(int)


def continues_note(samples, rate, center, midi):
    """Check for a periodic waveform spanning the candidate attack without a new energy rise."""
    width = round(0.032 * rate)
    if center < width or center + width > len(samples):
        return False
    window = samples[center - width:center + width]
    if np.sum(window[width:] ** 2) >= 1.1 * np.sum(window[:width] ** 2):
        return False
    # Search within a whole step of the estimated pitch as it moves.
    period = rate / (440 * 2 ** ((midi - 69) / 12))
    low, high = round(period * 2 ** (-2 / 12)), round(period * 2 ** (2 / 12))
    start = width // 2
    frame = window[start:start + width]
    shifted = window[start + low:start + width + high]
    corr = np.correlate(shifted, frame, mode="valid")
    energy = np.r_[0, np.cumsum(shifted ** 2)]
    norm = np.sum(frame ** 2) + energy[width:] - energy[:-width]
    # Normalize by both frames' energy so a sudden drop also breaks continuity.
    return np.any((norm > 0) & (2 * corr > 0.90 * norm))


def spectral_flux(frames):
    size = frames.shape[1]
    # Keep only the last spectrum across batches, including on long recordings.
    flux = np.empty(len(frames))
    previous = np.zeros((1, size // 2 + 1))
    taper = np.hanning(size)
    for first in range(0, len(frames), 256):
        batch = frames[first:first + 256]
        spectrum = np.log1p(np.abs(np.fft.rfft(batch * taper, axis=1)))
        diff = np.diff(spectrum, axis=0, prepend=previous)
        flux[first:first + len(batch)] = np.maximum(0, diff).mean(axis=1)
        previous = spectrum[-1:]
    return flux


def detect(samples, rate, *, suppress_retriggers=False):
    """Return one pitch per spectral attack. Chords are a known limitation."""
    hop = round(rate * 0.01)
    size = round(rate * 0.04)
    padded = np.pad(samples, (size // 2, size))
    frames = np.lib.stride_tricks.sliding_window_view(padded, size)[::hop]
    flux = spectral_flux(frames)
    if flux.max() < 1e-5:
        return []
    floor = np.median(flux) + 0.09 * (np.percentile(flux, 99) - np.median(flux))
    threshold = max(floor, 0.025 * flux.max())
    peaks = []
    for i, level in enumerate(flux):
        if level > threshold and level == max(flux[max(0, i - 4):i + 5]):
            peaks.append(i)

    width = round(rate * 0.09)
    bins = 2 ** (width - 1).bit_length() * 2
    indexes = harmonics(PITCHES, bins, rate)
    weights = 1 / np.sqrt(np.arange(1, 9))
    notes = []
    for i in peaks:
        start = i * hop
        if start + width // 2 >= len(samples):
            continue
        signal = samples[start:start + width]
        # A hard release can produce spectral flux even when the next frame is silent.
        if np.mean(signal[width // 3:] ** 2) < 1e-9:
            continue
        spec = np.abs(np.fft.rfft(signal * np.hanning(len(signal)), n=bins))
        # Zero-fill harmonics beyond Nyquist instead of wrapping to lower frequencies.
        peaks_at_pitch = np.pad(spec, (0, 1))[np.minimum(indexes, len(spec))]
        score = np.sqrt(peaks_at_pitch) @ weights
        if score.max() <= 0:
            continue
        midi = int(PITCHES[score.argmax()])
        if (suppress_retriggers and notes and abs(notes[-1][1] - midi) <= 2
                and continues_note(samples, rate, start, midi)):
            continue
        notes.append((start / rate, midi))
    return notes


def features(samples, rate, time, midi):
    start = round(time * rate)
    window = samples[start:start + round(rate * 0.12)]
    if len(window) < 2:
        raise ValueError("Note onset outside the recording")
    bins = 2 ** (len(window) - 1).bit_length() * 2
    spec = np.abs(np.fft.rfft(window * np.hanning(len(window)), n=bins))
    indexes = harmonics(midi, bins, rate)
    levels = np.pad(spec, (0, 1))[np.minimum(indexes, len(spec))]
    levels = np.log1p(100 * levels / max(levels.max(), 1e-8))
    pitch = (midi - 60) / 12
    return np.r_[1, pitch, pitch**2, levels, levels * pitch]


def fit(features, strings):
    x = np.asarray(features)
    y = np.eye(6)[np.asarray(strings) - 1]
    return np.linalg.solve(x.T @ x + np.eye(x.shape[1]), x.T @ y)


def best_string(midi, scores):
    options = candidates(midi)
    return int(options[np.argmax(scores[options - 1])])


def predict(midi, features, weights):
    return best_string(midi, features @ weights)


def score_notes(samples, rate, events, weights):
    return np.array([features(samples, rate, t, midi) @ weights for t, midi in events]).reshape(-1, 6)


def transcribe(samples, rate, weights, *, suppress_retriggers=False):
    events = detect(samples, rate, suppress_retriggers=suppress_retriggers)
    return assign_frets(events, score_notes(samples, rate, events, weights))
