"""Evaluate the complete playable-map search on held-out Q9–16 recordings."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from .corpus_v7 import location
from .data_v7 import FeatureBank, audio_arrays
from .events_v7 import GAP
from .generate_v7 import load_generator
from .metrics_v7 import f1, reference_metrics
from .timing_v7 import TICKS, clock_grid, timing_errors
from .train_accents_v7 import offsets


def secondary(times, fast):
    """Match the v7 benchmark's strong non-drum attacks under a quiet drum track."""
    frames = np.rint(times / 10).astype(int)[:, None] + np.arange(-2, 4)
    stems = fast[frames.clip(0, len(fast)-1), 64:].reshape(-1, 6, 4, 4).astype(float) / 24
    attack = stems[:, :, :, 1].max(1)
    active = stems[:, 3:, :, 0].mean(1) > -1.
    keep = (attack[:, 0] < .67) & ((attack[:, 1:] >= 1.5) & active[:, 1:]).any(1)
    return times[keep]


def alignment(notes, reference, timing, audio):
    """Primary measures use unmodified labels. Report chart offset correction separately."""
    fast = audio["fast"]
    heads = np.unique(np.asarray(notes)[:, 0])
    human = np.unique(reference[:, 0])
    accents = secondary(heads, fast)
    beats = clock_grid(timing, (len(fast)-1)*10)[0][::TICKS]
    offset = offsets(audio["flux"].reshape(-1), human, beats)[0]
    return dict(**reference_metrics(notes, reference), accent_f1=f1(accents, secondary(human, fast)),
                offset_ms=float(offset), aligned_onset_f1=f1(heads, human + offset),
                aligned_accent_f1=f1(accents, secondary(human + offset, fast)))


def play(generator, root, bank, record, seed):
    aid, q = record["audio"], record["q"]
    audio = audio_arrays(root, bank, aid)
    audio["beat_prior"] = np.load(location(root, "beats", aid, ".npy"))
    start = time.monotonic()
    generator.song(audio)
    chart, _ = generator.generate(q, candidates=32, rewrites=5, alternatives=16, seed=seed,
                                  cap=2, comfortable=True, bars=8)
    duration = time.monotonic() - start
    m = chart.metrics
    if (m["max_chord"] > 2 or m["illegal"] or m["close_rows"] or
            (m["min_gap"] != -1 and m["min_gap"] < GAP)):
        raise ValueError(f"Unplayable output for {record['id']}")
    # Reference notes and tempo are unavailable throughout generation and selection.
    with np.load(location(root, "notes", record["id"], ".npz")) as f:
        reference, timing = f["notes"], f["timing"]
    matches = alignment(chart.notes, reference, timing, audio)
    errors = timing_errors(generator.timing, timing, (len(audio["fast"])-1)*10)
    return dict(id=record["id"], requested=q, seed=seed, source=record["source"], seconds=duration,
                rating_error=abs(m["rating"]-q), peak_above_q=m["peak"]-q,
                **m, **matches, **errors)


def selection(root, path, split):
    records = {r["id"]: r for r in json.loads((root / "compiled.json").read_text())["records"]}
    chosen = [records[k] for k in json.loads(path.read_text())]
    if any(r["split"] != split for r in chosen) or len({r["group"] for r in chosen}) != len(chosen):
        raise ValueError(f"Expected distinct held-out recording groups from {split}")
    # Preserve the original index, including when a benchmark spans several rating ranges.
    return [(i, r) for i, r in enumerate(chosen) if 9 <= r["q"] <= 16]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("selection", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--split", choices=("val", "test"), required=True)
    parser.add_argument("--seed", type=int, default=7117)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    songs = selection(args.root, args.selection, args.split)
    bank = FeatureBank(args.root)
    engine = load_generator(args.checkpoint, group=4)
    rows = []
    for i, record in songs:
        row = play(engine, args.root, bank, record, args.seed + i)
        rows.append(row)
        print(len(rows), len(songs), record["id"], round(row["seconds"], 2), flush=True)
    fields = ("onset_f1", "accent_f1", "start_f1", "release_f1", "rating_error", "peak_above_q",
              "rapid_run", "finger_chains", "aligned_onset_f1", "aligned_accent_f1")
    means = {k: float(np.mean([r[k] for r in rows])) for k in fields}
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(dict(summary=means, rows=rows), allow_nan=False))
    print(json.dumps(means))


if __name__ == "__main__":
    main()
