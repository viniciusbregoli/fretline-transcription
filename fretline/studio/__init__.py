"""Embed local transcription in a practice player without a server."""

import base64
import json
from pathlib import Path

from ..fingering import OPEN
from ..network import POSITION, unpack
from ..polyphony import THRESHOLD
from ..spectrum import FREQUENCIES

ROOT = Path(__file__).parent


def encode(data):
    return base64.b64encode(data).decode("ascii")


def parameters(network):
    layers, layout = unpack(network)
    if any(len(bias) % 8 for _, bias in layers):
        raise ValueError("The browser model needs groups of eight output channels")
    return dict(harmonics=layout.partials.ravel().tolist(),
                layers=[dict(size=w.shape[0], dilation=d, channels=w.shape[2], width=w.shape[3],
                             bias=b.tolist(), weights=encode(w.astype("<f4").tobytes()))
                        for (w, b), d in zip(layers, layout.dilation, strict=True)])


def package(network):
    model = dict(frequencies=FREQUENCIES.tolist(), position=POSITION.tolist(), openStrings=OPEN.tolist(),
                 threshold=THRESHOLD, **parameters(network))
    if getattr(network, "second", None) is not None:
        model["second"] = parameters(network.second)
    profiles = getattr(network, "string_profiles", None)
    if profiles is not None:
        model["stringProfiles"] = profiles.tolist()
    try:
        from wasmtime import wat2wasm
    except ImportError:
        return model
    model["simd"] = encode(wat2wasm((ROOT / "convolution.wat").read_text()))
    return model


def embed(template, model, *, library=None):
    worker = weights = controls = practice = style = ""
    if model is not None:
        worker = "\n".join((ROOT / name).read_text() for name in
                           ("inference.js", "calibration.js", "decode.js", "tracking.js", "lead.js",
                            "slides.js", "prebend.js", "bend_path.js", "double_stops.js", "../levels.js", "engine.js"))
        weights = json.dumps(package(model), separators=(",", ":"), allow_nan=False)
        controls = "\n".join((ROOT / name).read_text() for name in ("import.js", "recorder.js", "practice.js"))
        practice = (ROOT / "practice.html").read_text()
        style = (ROOT / "practice.css").read_text()
    if library is not None:
        controls += "\n" + (ROOT / "library.js").read_text()
        practice += (ROOT / "library.html").read_text()
        style += (ROOT / "library.css").read_text()
        payload = json.dumps(library, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
        practice += f'<script id="libraryData" type="application/json">{payload}</script>'
    return (template.replace("__TRANSCRIBER__", worker)
            .replace("__WEIGHTS__", weights)
            .replace("__PRACTICE_DIALOG__", practice)
            .replace("__PRACTICE_STYLE__", style)
            .replace("__IMPORT_AUDIO__", controls))
