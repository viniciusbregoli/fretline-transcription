"""Read electric guitar recordings from local Guitar-TECHS archives."""

import io
import warnings
from zipfile import ZipFile

import numpy as np

from .spectrum import resample


def recording(root, guitarist, source, name, *, group=None):
    from scipy.io import wavfile

    if group is None:
        group = "singlenotes" if name == "allsinglenotes" else "techniques"
    stem = f"{guitarist}_{group}"
    with ZipFile(root / (stem + ".zip")) as archive, warnings.catch_warnings():
        warnings.filterwarnings("ignore", "Chunk \\(non-data\\) not understood", wavfile.WavFileWarning)
        path = f"{stem}/audio/{source}/{source}_{name}.wav"
        rate, samples = wavfile.read(io.BytesIO(archive.read(path)))
    if samples.dtype.kind == "i":
        samples = samples.astype(np.float32) / float(-np.iinfo(samples.dtype).min)
    if samples.ndim == 2:
        samples = samples.mean(axis=1)
    return resample(samples, rate)
