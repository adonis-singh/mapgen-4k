"""Bundle one selected policy, the fitted critic and the aggregate playtest profile for inference."""
import argparse
import json
from pathlib import Path

import torch

from .models_v7 import SCHEMA
from .preferences_v7 import fit
from .train_v7 import atomic_save


def package(checkpoint, critic, layers, acoustic, ballots, destination):
    actor = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    quality = torch.load(critic, map_location="cpu", weights_only=True, mmap=True)
    detail = torch.load(layers, map_location="cpu", weights_only=True, mmap=True)
    timing = torch.load(acoustic, map_location="cpu", weights_only=True, mmap=True)
    if actor["schema"] != SCHEMA or actor["phase"] not in ("audio", "quaver", "grpo"):
        raise ValueError("An audio-trained mapgen checkpoint is required")
    profile = fit(json.loads(ballots.read_text()))
    metadata = {k:actor[k] for k in ("phase", "step", "score", "blind")}
    metadata["critic_pair_accuracy"] = quality["score"]
    metadata["layer_validation"] = detail["validation"]
    metadata["accent_validation"] = timing["stats"]
    destination.parent.mkdir(exist_ok=True, parents=True)
    atomic_save(dict(schema=SCHEMA, config=actor["config"], model=actor["model"],
                     critic=quality["model"], layers=detail["model"], acoustic=timing["model"], preference=profile, provenance=metadata), destination)
    print(destination, destination.stat().st_size, "bytes", json.dumps(metadata))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("critic", type=Path)
    parser.add_argument("layers", type=Path)
    parser.add_argument("acoustic", type=Path)
    parser.add_argument("ballots", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    package(args.checkpoint, args.critic, args.layers, args.acoustic, args.ballots, args.destination)
