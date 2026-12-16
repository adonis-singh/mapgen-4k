"""Measure incremental information about human note attacks and releases in frozen audio features."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .corpus_v7 import location
from .storage_v7 import FeatureBank


def average_precision(y, score):
    true = y[np.argsort(-score)]
    return float((true * true.cumsum() / np.arange(1, len(true) + 1)).sum() / true.sum())


def measure(cache, records):
    bank = FeatureBank(cache)
    grams = None
    tests = []
    torch.set_float32_matmul_precision("high")
    for i, record in enumerate(records):
        aid = record["audio"]
        wave, mid = bank[aid]
        with np.load(location(cache, "pitch", aid, ".npz")) as f:
            pitch = f["piano"].astype(np.float32)
        with np.load(location(cache, "notes", record["id"], ".npz")) as f:
            notes = f["notes"]
        nt = min(len(pitch), len(mid), len(wave) // 4)
        onset = notes[:, 0]
        hold = notes[notes[:, 2] > 0]
        y = np.zeros((nt, 3), np.float32)
        for k, times in enumerate((onset, hold[:, 0], hold[:, 2])):
            y[(times / 40).round().astype(int).clip(0, nt - 1), k] = 1.
        sharp = wave[:nt*4].astype(np.float32).reshape(nt, 4, 80)
        x = np.concatenate((sharp.mean(1), sharp.max(1), mid[:nt], pitch[:nt]), axis=1)
        if i >= len(records) * .8:
            tests.append((x, y))
            continue
        z = torch.as_tensor(np.column_stack([np.ones(nt, np.float32), x, y]), device="cuda")
        if grams is None:
            grams = torch.zeros((z.shape[1], z.shape[1]), device="cuda", dtype=torch.float64)
        grams.add_((z.T @ z).double())
    cov = grams / grams[0, 0]
    means = cov[0, 1:]
    cov = cov[1:, 1:] - torch.outer(means, means)
    sd = cov.diag().clamp_min(1e-6).sqrt()
    cov = (cov / torch.outer(sd, sd)).cpu().numpy()
    mean, std = means.cpu().numpy()[:-3], sd.cpu().numpy()[:-3]
    scores = {}
    for family, cols in (("mix_dynamics", 160), ("add_spectra", 364), ("add_basic_pitch", 540)):
        w = np.linalg.solve(cov[:cols,:cols] + .10 * np.eye(cols), cov[:cols, -3:])
        results = []
        for x, y in tests:
            values = ((x[:, :cols] - mean[:cols]) / std[:cols]) @ w
            results.append([average_precision(a, b) for a, b in zip(y.T, values.T)])
        scores[family] = dict(zip(("attack", "start", "release"), np.mean(results, axis=0).tolist()))
    return dict(train_songs=len(records)-len(tests), held_out_songs=len(tests), mean_song_ap=scores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--vram-fraction", type=float, default=.42)
    args = parser.parse_args()
    torch.cuda.set_per_process_memory_fraction(args.vram_fraction)
    cache = args.root / "cache"
    records = json.loads((cache / "probe.json").read_text())
    metrics = measure(cache, records)
    print(json.dumps(metrics, indent=2))
    (args.root / "metrics" / "probe.json").write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
