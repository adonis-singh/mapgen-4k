"""Compile compact chart-side data before training, independent of GPU feature extraction."""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path

import numpy as np

from .analysis_v7 import analyse_chart
from .corpus_v7 import location
from .events_v7 import Events, encode, limits, sequence
from .rating_v7 import rating_profile
from .timing_v7 import TICKS, clock_grid


def chart_metadata(record, seq, style, beats):
    # The playable projection can merge rapid rows and trim or remove holds.
    # Label the actual sequence seen by the policy. Keep the requested rating
    # and the unmodified reference for blind evaluation and sampling quotas.
    actions = seq[seq[:, 2] != 0]
    chart = Events(actions[:, 0], actions[:, 2], actions[:, 3])
    target_q, _, _ = rating_profile(chart.notes())
    return dict(record, target_q=target_q, style=style.tolist(), events=len(seq), beats=beats)


def compile_record(cache, record):
    path = location(cache, "charts", record["id"], ".npz")
    if path.exists():
        with np.load(path) as a:
            return chart_metadata(record, a["seq"], a["style"], len(a["pulse"]))
    with np.load(location(cache, "notes", record["id"], ".npz")) as f:
        timing, notes = f["timing"], f["notes"]
    duration = record["duration"] * 1000
    grid, pulse = clock_grid(timing, duration)
    bounds = limits(grid, duration)
    events = encode(notes, grid, duration)
    seq = sequence(events, *bounds)
    style, plan = analyse_chart(events, grid[TICKS//2::TICKS])
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, timing=timing, bounds=np.array(bounds, np.int32), seq=seq, pulse=pulse, grid=grid,
             style=style, plan=plan.astype(np.float16))
    tmp.replace(path)
    return chart_metadata(record, seq, style, len(pulse))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("-j", type=int, default=6)
    args = parser.parse_args()
    data = json.loads((args.cache / "index.json").read_text())
    with ProcessPoolExecutor(args.j) as pool:
        records = []
        for i, record in enumerate(pool.map(compile_record, repeat(args.cache), data["records"], chunksize=40), 1):
            records.append(record)
            if i % 2000 == 0:
                print(i, "compiled", flush=True)
    tmp = args.cache / "compiled.part"
    tmp.write_text(json.dumps(dict(data, records=records)))
    tmp.replace(args.cache / "compiled.json")
    print(len(records), "charts,", sum(r["events"] for r in records), "event targets,",
          sum(r["events"] > 8192 for r in records), "multi-window charts")


if __name__ == "__main__":
    main()
