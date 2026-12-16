"""Learn chart event salience on a 10 ms clock, then fine-tune on aligned targets."""

from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
import math
from pathlib import Path
import time

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.special import softmax
import torch
from torch.nn import functional as F

from .accents_v7 import AcousticClock, LABELS, WIDTH, features
from .corpus_v7 import location
from .events_v7 import ACTIONS, CHORD, DOWN, UP
from .layers_v7 import MIN_Q, MAX_Q, layer_context
from .storage_v7 import FeatureBank
from .timing_v7 import TICKS
from .train_layers_v7 import Windows

TASKS = (1.0, 0.33, 0.27, 0.39, 0.45, 0.32)


def target(length, times, width):
    result = np.zeros(length, np.int8)
    peaks = times.astype(np.float32)[:, None]
    index = (np.rint(peaks / 10).astype(np.int32) + np.arange(-5, 6, dtype=np.int32)).clip(0, length - 1)
    strength = np.rint(127 * np.exp(-0.5 * ((index * 10.0 - peaks) / width) ** 2)).astype(np.int8)
    np.maximum.at(result, index, strength)
    return result


def targets(n, seq, clock):
    action = seq[seq[:, 2] > 0]
    t = action[:, 3]
    tokens = action[:, 2]
    lanes = ACTIONS[tokens]
    taps = [CHORD[tokens] > 0, (lanes == DOWN).any(1), (lanes == UP).any(1), CHORD[tokens] > 1]
    out = [target(n, t[mask], 15.0) for mask in taps]
    out.extend([target(n, clock[::TICKS], 17.0), target(n, clock[:: TICKS // 2], 17.0)])
    return np.column_stack(out)


@lru_cache(maxsize=1)
def bank(root):
    return FeatureBank(root)


def load_features(root, key):
    fast, mid, *_ = bank(root)[key]
    with np.load(location(root, "pitch", key, ".npz")) as file:
        flux = file["flux"].reshape(-1)
        if len(flux) < len(fast) * 2:
            flux = np.pad(flux, (0, 2 * len(fast) - len(flux)), mode="edge")
        return features(fast, mid, flux, file["piano"])


def offsets(flux, onsets, beat):
    """Estimate the systematic chart offset from repeated spectral transients.
    Use separate halves to attenuate accidental matches to syncopation."""
    rise = gaussian_filter1d(np.log1p(flux.reshape(-1).astype("f")), 1.4)
    lag = np.arange(-14, 15)
    parts = []
    for times in (beat, onsets):
        profile = rise[(np.rint(times[:, None] / 5.0).astype(int) + lag).clip(0, len(rise) - 1)]
        group = np.array_split(profile, 2)
        parts.append(np.stack([v.mean(0) for v in group]))
    scores = 0.65 * parts[0] + 0.35 * parts[1]
    strength = scores.max(1) - np.median(scores, axis=1)
    prior = lag * lag / 650.0
    rel = (scores - scores.mean(1, keepdims=True)) * 26 - prior
    estimated = (softmax(rel, axis=1) @ lag) * 5
    diff = abs(estimated[1] - estimated[0])
    support = np.clip(strength.mean() / 0.25, 0.0, 1.0) * np.clip((35.0 - diff) / 20.0, 0.0, 1.0)
    # Use the joint maximum but only in a narrow neighbourhood of the peak.
    avg = rel.mean(0)
    window = abs(lag - lag[avg.argmax()]) <= 3
    shift = support * 5 * (softmax(avg[window]) @ lag[window])
    return np.array([shift, *estimated, *strength], np.float32)


def pack(args):
    root, r, align = args
    signal = load_features(root, r["audio"])
    with np.load(location(root, "charts", r["id"], ".npz")) as chart:
        seq = chart["seq"].astype("f")
        grid = chart["grid"]
    adj = np.zeros(5, np.float32)
    if align:
        with np.load(location(root, "pitch", r["audio"], ".npz")) as a:
            adj = offsets(a["flux"], seq[CHORD[seq[:, 2].astype(int)] > 0, 3], grid[::TICKS])
    seq[:, 3] += adj[0]
    seq = seq.astype(np.int32)
    y = targets(len(signal), seq, grid + adj[0])
    s = r["style"]
    context = layer_context(r["q"], s[0], s[4], s[5])
    return np.column_stack((signal, y)), context, adj


def prepare(root, out, align, workers):
    records = json.load((root / "compiled.json").open())["records"]
    recordings = bank(root)
    out.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(workers) as pool:
        for split in ("val", "train"):
            sel = [
                r
                for r in records
                if r["split"] == split
                and MIN_Q <= r["q"] <= MAX_Q
                and not r["chart_only"]
                and r["audio"] in recordings.rows
            ]
            sel.sort(key=lambda r: recordings.rows[r["audio"]][:2])
            t0 = time.monotonic()
            index = []
            offset = 0
            shifts = []
            with (out / (split + ".bin")).open("wb") as f:
                for j in range(0, len(sel), 256):
                    for mat, context, adj in pool.map(
                        pack, ((root, r, align) for r in sel[j : j + 256]), chunksize=2
                    ):
                        mat.tofile(f)
                        index.append((offset, len(mat), *context))
                        shifts.append(adj)
                        offset += len(mat)
                    if j % 3072 == 0 or len(index) == len(sel):
                        print(split, len(index), offset, round(time.monotonic() - t0, 1), flush=True)
            np.save(out / (split + ".npy"), np.array(index, np.float64))
            np.save(out / (split + "-offset.npy"), np.asarray(shifts))
            for source in sorted({r["source"] for r in sel}):
                take = np.asarray(shifts)[[r["source"] == source for r in sel]]
                print(
                    source,
                    len(take),
                    "offset percentiles (ms)",
                    np.percentile(take[:, 0], [10, 25, 50, 75, 90]).round(2),
                    "median difference between song halves (ms)",
                    np.median(abs(take[:, 1] - take[:, 2])).round(1),
                    flush=True,
                )


class FrameWindows(Windows):
    def __init__(self, root, split, device):
        super().__init__(root, split, device, width=1536, channels=WIDTH, targets=LABELS, scale=127.0)

    def crop(self, offset, length):
        # Jitter each interval in place to retain coverage of long songs.
        radius = len(self.step) // 2
        shift = torch.randint(-radius, radius, (len(offset),), device=offset.device)
        return (offset + shift).clamp_min(0).minimum((length - len(self.step)).clamp_min(0))


def emphasis(x):
    # The onset channel of each separated source is standardized per recording.
    return 1.0 + 0.4 * ((x[:, :, 17] < 16) & (x[:, :, [21, 25, 29]].amax(2) > 36)).float()


@torch.no_grad()
def evaluate(model, data, batch):
    model.eval()
    total = torch.zeros(2, device=data.frames.device)
    task = torch.tensor(TASKS, device=data.frames.device)
    for x, context, valid, y in data.batches(batch, False):
        with torch.autocast("cuda", torch.bfloat16):
            p = model.probabilities(x, context, valid)
        loss = F.binary_cross_entropy(p, y, reduction="none")
        total[0] += ((loss @ task) * valid).sum()
        total[1] += valid.sum()
    return float(total[0] / total[1])


def train(root, dest, batch, epochs, init, fraction):
    torch.manual_seed(20261214)
    torch.set_num_threads(3)
    torch.cuda.set_per_process_memory_fraction(fraction)
    start = time.monotonic()
    device = "cuda"
    model = AcousticClock().to(device)
    if init:
        checkpoint = torch.load(init, map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint["model"])
    data = FrameWindows(root, "train", device)
    val = FrameWindows(root, "val", device)
    steps = math.ceil(len(data.indices) / batch)
    lr = 0.00035 if init else 0.00125
    opt = torch.optim.AdamW(model.parameters(), lr=lr, fused=True, betas=(0.9, 0.97), weight_decay=0.025)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt, lr, epochs * steps, pct_start=0.07, cycle_momentum=False
    )
    task = torch.tensor(TASKS, device=device)
    best = float("inf")
    dest.mkdir(exist_ok=True, parents=True)
    since_best = 0
    for epoch in range(1, epochs + 1):
        model.train()
        total = torch.zeros((), device=device)
        for x, context, valid, y in data.batches(batch, True):
            with torch.autocast("cuda", torch.bfloat16):
                logits = model(x, context, valid)
            losses = (
                F.binary_cross_entropy_with_logits(logits, y, pos_weight=model.odds, reduction="none") @ task
            )
            loss = (losses * valid * emphasis(x)).sum() / valid.sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            schedule.step()
            total += loss.detach()
        stats = dict(
            epoch=epoch,
            elapsed=round(time.monotonic() - start, 1),
            train=float(total) / steps,
            loss=evaluate(model, val, batch),
        )
        print(json.dumps(stats), flush=True)
        since_best += 1
        if stats["loss"] < best:
            best = stats["loss"]
            since_best = 0
            torch.save(dict(model=model.state_dict(), stats=stats), dest / "best.tmp")
            (dest / "best.tmp").replace(dest / "best.pt")
        if since_best == 3:
            break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("cache", type=Path)
    prep.add_argument("data", type=Path)
    prep.add_argument("--align", action="store_true")
    prep.add_argument("--workers", type=int, default=10)
    fit = sub.add_parser("train")
    fit.add_argument("data", type=Path)
    fit.add_argument("run", type=Path)
    fit.add_argument("--init", type=Path)
    fit.add_argument("--epochs", type=int, required=True)
    fit.add_argument("--batch", type=int, default=64)
    fit.add_argument("--vram-fraction", type=float, default=0.70)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.cache, args.data, args.align, args.workers)
    else:
        train(args.data, args.run, args.batch, args.epochs, args.init, args.vram_fraction)


if __name__ == "__main__":
    main()
