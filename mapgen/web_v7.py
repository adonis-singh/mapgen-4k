"""Generate one mapset and release GPU memory when the process exits."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

from .decode_v7 import finish_decode, start_decode


def run(request, *, decode_handle=None):
    start = time.monotonic()
    song = Path("audio.mp3")
    if decode_handle is None:
        decode_handle = start_decode(song.read_bytes())

    def progress(stage):
        print(json.dumps({"stage": stage, "elapsed": round(time.monotonic() - start, 1)}), flush=True)

    progress("Separating instruments and finding beats")
    import torch
    from .export import write_mapset
    from .generate_v7 import DEFAULT_SEED, chart_diffs, extract_audio, load_generator, preload_generator

    torch.cuda.set_per_process_memory_fraction(request["gpu_fraction"])
    torch.manual_seed(DEFAULT_SEED)

    ckpt = Path(request["checkpoint"])
    levels = request["levels"]
    stereo = finish_decode(decode_handle)
    audio, preloaded = extract_audio(song, Path(request["weights"]),
                                     on_cpu_done=lambda: preload_generator(ckpt),
                                     recognize=isinstance(levels, str), progress=progress,
                                     stereo=stereo)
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
    _song = Path("audio.mp3")
    _handle = start_decode(_song.read_bytes()) if _song.is_file() else None
    run(json.load(sys.stdin), decode_handle=_handle)
