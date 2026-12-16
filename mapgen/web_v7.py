"""Generate one mapset and release GPU memory when the process exits."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import torch

from .export import ChartDiff, difficulty_label, write_mapset
from .generate_v7 import DEFAULT_SEED, extract_audio, load_generator, preload_generator


def run(request):
    torch.cuda.set_per_process_memory_fraction(request["gpu_fraction"])
    torch.manual_seed(DEFAULT_SEED)
    start = time.monotonic()

    def progress(stage):
        print(json.dumps({"stage": stage, "elapsed": round(time.monotonic() - start, 1)}), flush=True)

    song = Path("audio.mp3")
    progress("Separating instruments and finding beats")
    ckpt = Path(request["checkpoint"])
    audio, preloaded = extract_audio(song, Path(request["weights"]),
                                     on_cpu_done=lambda: preload_generator(ckpt))
    progress("Planning patterns")
    generator = load_generator(ckpt, group=4, preloaded=preloaded)
    generator.song(audio)
    levels = request["levels"]
    results = generator.mapset(levels, progress=progress)
    diffs = []
    summary = []
    for q, (candidate, edits) in zip(levels, results, strict=True):
        diffs.append(ChartDiff(difficulty_label(q), candidate.notes, q))
        summary.append(
            {
                "q": q,
                "measured": round(candidate.metrics["rating"], 2),
                "notes": len(candidate.notes),
                "edits": sum(e["accepted"] for e in edits[1:]),
            }
        )
    progress("Packing the map")
    cover = Path("cover.jpg")
    paths = write_mapset(song, diffs, generator.timing, Path.cwd(), request["title"], request["artist"],
                         qp_cover=cover if cover.is_file() else None)
    paths["qp"].replace("map.qp")
    print(json.dumps({"charts": summary, "elapsed": round(time.monotonic() - start, 1)}), flush=True)


if __name__ == "__main__":
    run(json.load(sys.stdin))
