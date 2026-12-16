"""Generate one mapset and release GPU memory when the process exits."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import torch

from .export import write_mapset
from .generate_v7 import DEFAULT_SEED, chart_diffs, extract_audio, load_generator, preload_generator


def run(request):
    torch.cuda.set_per_process_memory_fraction(request["gpu_fraction"])
    torch.manual_seed(DEFAULT_SEED)
    start = time.monotonic()

    def progress(stage):
        print(json.dumps({"stage": stage, "elapsed": round(time.monotonic() - start, 1)}), flush=True)

    song = Path("audio.mp3")
    progress("Separating instruments and finding beats")
    ckpt = Path(request["checkpoint"])
    levels = request["levels"]
    audio, preloaded = extract_audio(song, Path(request["weights"]),
                                     on_cpu_done=lambda: preload_generator(ckpt),
                                     recognize=isinstance(levels, str), progress=progress)
    progress("Planning patterns")
    generator = load_generator(ckpt, group=4, preloaded=preloaded)
    generator.song(audio)
    results = generator.mapset(levels, progress=progress)
    diffs = chart_diffs(levels, results)
    summary = []
    for diff, (candidate, edits) in zip(diffs, results, strict=True):
        summary.append(
            {
                "q": diff.rating,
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
