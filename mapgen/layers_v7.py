"""Beat-synchronous features for learning which parts of a mix human players follow."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
import time

import numpy as np

from .events_v7 import ACTIONS, CHORD, DOWN, UP
from .storage_v7 import FeatureBank
from .timing_v7 import TICKS

STEP = TICKS // 4
MIN_Q, MAX_Q = 7.0, 18.0
# Four groups of eight stem features, 24 mix bands, 12 pitch features,
# 4 flux measurements, and 8 metrical features. Targets occupy the last 4 columns.
CHANNELS = 80
TRIPLE_METER = 75  # fourth component of the per-beat pulse features
CONTEXT = 5
TARGETS = 4


def _around(t, hop, size, offsets):
    centre = np.rint(t / hop).astype(np.int32)
    return (centre[:, None] + np.asarray(offsets, np.int32)).clip(0, size - 1)


def layer_features(fast, mid, piano, flux, grid, pulse):
    """Measure a short attack separately from what was sustained before it.

    Normalization is per recording in the audio front end. No chart labels or
    chart-derived timings enter this function at generation time.
    """
    t = grid[::STEP]
    near = _around(t, 10, len(fast), range(-4, 6))
    dynamics = fast[near, 64:].reshape(len(t), 10, 4, 4).astype(np.float32) / 24
    energy, attack, slope, colour = dynamics.transpose(3, 0, 1, 2)
    before, after = energy[:, :3].mean(1), energy[:, 5:].mean(1)
    # The 24 log-mel bands of each instrument expose pitch changes even if the
    # instrument is legato and its amplitude stays the same.
    window = _around(t, 40, len(mid), [-2, -1, 0, 1, 2])
    timbre = mid[window, :96].reshape(len(t), 5, 4, 24).astype(np.float32) / 24
    change = timbre[:, 3:].mean(1) - timbre[:, :2].mean(1)
    stems = np.stack(
        (
            after,
            after - before,
            attack[:, 2:8].max(1),
            attack[:, 2:8].mean(1),
            slope[:, 4],
            colour[:, 5:].mean(1),
            np.maximum(0, change).mean(2),
            np.maximum(0, -change).mean(2),
        ),
        axis=2,
    ).reshape(len(t), 32)

    bands = fast[near, :64].reshape(len(t), 10, 8, 8).mean(3, dtype=np.float32) / 24
    post = bands[:, 5:].mean(1)
    mix = np.column_stack((post, post - bands[:, :3].mean(1), np.diff(bands[:, 1:9], axis=1).max(1)))

    pitch = piano[window.clip(max=len(piano) - 1)].astype(np.float32).reshape(len(t), 5, 2, 4, 22) / 255
    sustain = pitch[:, :, 0]
    movement = sustain[:, 3:].mean(1) - sustain[:, :2].mean(1)
    keys = np.column_stack((pitch[:, 1:4, 1].max((1, 3)), movement.max(2), -movement.min(2))) * 4
    flux = flux.reshape(-1)
    transients = flux[_around(t, 5, len(flux), range(-9, 11))].astype(np.float32)
    hits = np.log1p(np.column_stack([v.max(1) for v in np.split(transients, 4, axis=1)]))

    sub = np.arange(len(t)) % 4
    beat = np.repeat(pulse, 4, axis=0)
    position = np.column_stack((beat, sub == 0, sub == 2, sub == 1, sub == 3))
    values = np.column_stack((stems, mix, keys, hits, position))
    return np.rint(values * 24).clip(-127, 127).astype(np.int8)


def layer_context(q, nps, holds, chords):
    return np.asarray(
        ((q - 12) / 4, (nps - 7) / 3, (holds - 0.1) * 5, (chords - 0.3) * 3, nps * (1 - holds) / 8),
        dtype=np.float32,
    )


def layer_targets(seq, grid):
    """Count a jump once for rhythm. A release alone cannot cover a new sound."""
    events = seq[seq[:, 2] != 0]
    anchor = grid[::STEP]
    idx = np.rint(events[:, 0] / STEP).astype(int).clip(0, len(anchor) - 1)
    # Use the annotated millisecond clock, including small recording offsets.
    keep = np.abs(anchor[idx] - events[:, 3]) <= 35.0
    idx = idx[keep]
    token = events[keep, 2]
    action = ACTIONS[token]
    labels = np.column_stack(
        (CHORD[token] > 0, (action == DOWN).any(1), (action == UP).any(1), CHORD[token] > 1)
    )
    out = np.zeros((len(anchor), TARGETS), np.int8)
    np.maximum.at(out, idx, labels)
    return out


@lru_cache(maxsize=1)
def _features(root):
    return FeatureBank(root)


def _pack(args):
    root, row = args
    aid, cid = row["audio"], row["id"]
    fast, mid, *_ = _features(root)[aid]
    with (
        np.load(root / "pitch" / aid[:2] / (aid + ".npz")) as audio,
        np.load(root / "charts" / cid[:2] / (cid + ".npz")) as chart,
    ):
        grid, pulse = chart["grid"], chart["pulse"]
        features = layer_features(fast, mid, audio["piano"], audio["flux"], grid, pulse)
        targets = layer_targets(chart["seq"], grid)
    style = row["style"]
    context = layer_context(row["q"], style[0], style[4], style[5])
    return np.column_stack((features, targets)), context


def prepare(root, output, workers):
    records = json.loads((root / "compiled.json").read_text())["records"]
    bank = _features(root)
    output.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(workers) as pool:
        for split in ("val", "train"):
            rows = [
                r
                for r in records
                if r["split"] == split
                and not r["chart_only"]
                and MIN_Q <= r["q"] <= MAX_Q
                and r["audio"] in bank.rows
            ]
            rows.sort(key=lambda r: bank.rows[r["audio"]][:2])
            start = time.monotonic()
            idx = []
            offset = 0
            with (output / (split + ".bin")).open("wb") as stream:
                for r, (values, context) in zip(
                    rows, pool.map(_pack, ((root, r) for r in rows), chunksize=8), strict=True
                ):
                    idx.append([offset, len(values), *context])
                    offset += len(values)
                    values.tofile(stream)
                    if len(idx) % 1000 == 0:
                        print(
                            split, len(idx), len(rows), offset, round(time.monotonic() - start, 1), flush=True
                        )
            np.save(output / (split + ".npy"), np.asarray(idx, np.float64))
            print(
                split,
                len(idx),
                "charts",
                len({r["audio"] for r in rows}),
                "recordings",
                offset,
                "steps",
                round(time.monotonic() - start, 1),
                "seconds",
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    prepare(args.cache, args.output, args.workers)
