"""Compare the offline sheet's pulse estimates to GuitarSet tempos."""

import argparse
import json
from pathlib import Path
import subprocess

import numpy as np

from .benchmark import recordings
from .network import load_model
from .polyphony import transcribe


def estimates(parts):
    # Run the actual studio code. No titles, file durations or labels reach it.
    js = (Path(__file__).with_name("score") / "pulse.js").read_text()
    js += """
const lists=JSON.parse(require("node:fs").readFileSync(0,"utf8"));
console.log(JSON.stringify(lists.map(list=>{
  if(!list.length)return null;
  const pulse=estimatePulse(list);
  return pulse.free?null:pulse.bpm;
})));
"""
    result = subprocess.run(["node", "-e", js], input=json.dumps(parts, allow_nan=False),
                            capture_output=True, text=True, check=True)
    return json.loads(result.stdout)


def tempo(labels):
    return next(a["data"][0]["value"] for a in labels["annotations"] if a["namespace"] == "tempo")


def evaluate(root, model, player):
    predictions, reference = {}, {}
    for part in ("solo", "comp"):
        for name, samples, rate, bpm in recordings(root, {player}, tempo, part=part):
            piece = name.removesuffix(f"_{part}.jams")
            reference[piece] = bpm
            notes = transcribe(samples, rate, model)
            predictions[piece, part] = [dict(t=n.time, midi=n.midi, end=n.end) for n in notes]
    if not reference:
        raise ValueError("No tempo annotations found")
    for piece in reference:
        both = predictions[piece, "solo"] + predictions[piece, "comp"]
        predictions[piece, "both"] = sorted(both, key=lambda n: n["t"])
    values = estimates(list(predictions.values()))
    results = {part: dict(within_2_percent=0, misses=[]) for part in ("solo", "comp", "both")}
    for (piece, part), estimate in zip(predictions, values, strict=True):
        bpm = reference[piece]
        if estimate is not None and abs(estimate - bpm) <= .02 * bpm:
            results[part]["within_2_percent"] += 1
        else:
            results[part]["misses"].append(dict(piece=piece, reference=bpm, estimate=estimate))
    return dict(player=player, pieces=len(reference), results=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("runs/ensemble-acoustic.npz"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--player", choices=("00", "01", "02", "03", "04"), default="04")
    args = parser.parse_args()
    with np.load(args.model, allow_pickle=False) as data:
        if args.player in data["training_players"]:
            parser.error("Choose a model trained without the evaluation player")
    print(json.dumps(evaluate(args.data, load_model(args.model), args.player), indent=2))


if __name__ == "__main__":
    main()
