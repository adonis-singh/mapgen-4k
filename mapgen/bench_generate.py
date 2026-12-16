"""Benchmark end-to-end mapgen generation latency, VRAM, and chart metrics."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import torch

from .export import ChartDiff, difficulty_label, parse_difficulties, write_mapset
from .generate_v7 import DEFAULT_REWRITES, DEFAULT_SEED, extract_audio, load_generator, preload_generator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--difficulties", default="12")
    parser.add_argument("--gpu-fraction", type=float)
    parser.add_argument("--group", type=int, default=4)
    parser.add_argument("--candidates", type=int, default=32)
    parser.add_argument("--rewrites", type=int, default=DEFAULT_REWRITES)
    parser.add_argument("--alternatives", type=int, default=16)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--out-dir", type=Path)
    args = parser.parse_args()

    levels = parse_difficulties(12.0, args.difficulties)
    if args.gpu_fraction and torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(args.gpu_fraction)
    torch.manual_seed(args.seed)

    def sync():
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    t0 = time.monotonic()
    audio, preloaded = extract_audio(args.audio, args.weights,
                                     on_cpu_done=lambda: preload_generator(args.checkpoint))
    sync()
    t_audio = time.monotonic()
    engine = load_generator(args.checkpoint, group=args.group, preloaded=preloaded)
    sync()
    t_load = time.monotonic()
    engine.song(audio)
    sync()
    t_song = time.monotonic()
    results = engine.mapset(levels, candidates=args.candidates, rewrites=args.rewrites,
                            alternatives=args.alternatives, seed=args.seed)
    sync()
    t_mapset = time.monotonic()
    if args.out_dir is not None:
        diffs = [ChartDiff(difficulty_label(q), c.notes, q) for q, (c, _) in zip(levels, results, strict=True)]
        write_mapset(args.audio, diffs, engine.timing, args.out_dir, args.audio.stem, "Unknown")
    t_end = time.monotonic()

    summary = dict(
        audio=args.audio.name,
        levels=levels,
        timings=dict(
            extract_audio=round(t_audio - t0, 3),
            load_generator=round(t_load - t_audio, 3),
            song=round(t_song - t_load, 3),
            mapset=round(t_mapset - t_song, 3),
            pack=round(t_end - t_mapset, 3),
            total=round(t_end - t0, 3),
        ),
        peak_vram_mib=dict(
            allocated=round(torch.cuda.max_memory_allocated() / 1024**2, 1),
            reserved=round(torch.cuda.max_memory_reserved() / 1024**2, 1),
        ) if torch.cuda.is_available() else None,
        charts=[
            dict(
                q=q,
                measured=round(c.metrics["rating"], 2),
                peak=round(c.metrics["peak"], 2),
                p90=round(c.metrics["p90"], 2),
                holds=round(c.metrics["holds"], 4),
                notes=len(c.notes),
                edits=sum(e["accepted"] for e in edits[1:]),
                score=round(c.score, 4),
                illegal=int(c.metrics["illegal"]),
                close_rows=int(c.metrics["close_rows"]),
            )
            for q, (c, edits) in zip(levels, results, strict=True)
        ],
    )
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
