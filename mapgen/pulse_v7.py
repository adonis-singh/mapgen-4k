"""Frozen beat evidence for audio-only evaluation, post-training, and inference."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time
from urllib.request import urlopen

from beat_this.inference import Audio2Frames
import numpy as np
import torch

from .corpus_v7 import location, save_bytes
from .decode_v7 import decode

CHECKPOINT = "https://cloud.cp.jku.at/public.php/dav/files/7ik4RrBKTS273gp/final0.ckpt"
SHA256 = "8c328b45f59d8dd3dff219253ff6a8d6482be57d0133a29140e2febbf8eb8331"


class BeatPrior:
    def __init__(self, weights, device="cuda"):
        path = weights / "beat-this/final0.ckpt"
        if not path.exists():
            with urlopen(CHECKPOINT, timeout=120) as response:
                save_bytes(path, response.read())
        if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
            raise ValueError(f"Incorrect Beat This! checkpoint at {path}")
        self.model = Audio2Frames(str(path), device=device, float16=str(device).startswith("cuda"))

    @torch.inference_mode()
    def __call__(self, stereo):
        beat, down = self.model(stereo.T, 44100)
        return torch.stack((beat, down), -1).float().sigmoid().half().cpu().numpy()


def rollout_order(records, seed=7117, count=5000):
    """Sample complete training charts without replacement or reuse of held-out groups."""
    candidates = [r for r in records if r["split"]=="train" and not r["chart_only"] and
                  4<=r["q"]<=30 and r["events"]<=6600]
    weights = np.array([r["quality"]**2 * (3 if 9<=r["q"]<=16 else 1)
                        for r in candidates])
    rng = np.random.default_rng(seed)
    ids = rng.choice(len(candidates), count, replace=False, p=weights/weights.sum())
    return [candidates[i]["id"] for i in ids]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--count", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=7117)
    args = parser.parse_args()
    root = args.cache
    rows = json.loads((root / "compiled.json").read_text())["records"]
    index = {x["id"]: x for x in rows}
    keys = [k for name in ("dev.json", "test.json") for k in json.loads((root/name).read_text())]
    rollout = rollout_order(rows, args.seed, args.count)
    (root/"rollouts.json").write_text(json.dumps(rollout))
    songs = list(dict.fromkeys([index[k]["audio"] for k in keys + rollout]))
    print(len(songs), "recordings", flush=True)
    net = BeatPrior(args.weights, args.device)
    t0 = time.monotonic()
    for i, key in enumerate(songs, 1):
        output = location(root,"beats",key,".npy")
        if not output.exists():
            output.parent.mkdir(exist_ok=True,parents=True)
            data = location(root,"audio",key,".audio").read_bytes()
            tmp = output.with_suffix(".writing.npy")
            np.save(tmp, net(decode(data)))
            tmp.replace(output)
        if i%100==0 or i in (24,len(songs)):
            print(i, "ready", round(time.monotonic()-t0,1), flush=True)


if __name__ == "__main__":
    main()
