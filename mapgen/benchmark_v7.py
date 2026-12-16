"""Choose fixed, audio-disjoint development and test sets before measuring generated charts."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from .corpus_v7 import location
from .timing_v7 import musical_timing


def select(records, split, quotas, *, seed, cache):
    rng = np.random.default_rng(seed)
    buckets = [[] for _ in quotas]
    for r in records:
        if r["split"] != split or r["chart_only"] or r["events"]>7900:
            continue
        for bucket, (lo, hi, _) in zip(buckets, quotas):
            if lo <= r["q"] < hi:
                bucket.append(r)
                break
    selected = []
    used = set()
    for bucket, (lo, hi, n) in zip(buckets, quotas):
        rng.shuffle(bucket)
        # Spread sources evenly where available. Include tempo changes and long songs within each band.
        by_source = Counter()
        for i in range(n):
            want_variable = i%8 == 3
            want_long = i%12 == 5
            preferred = sorted(bucket, key=lambda x:(by_source[x["source"]], want_long and x["duration"]<240))
            for r in preferred:
                if r["group"] in used:
                    continue
                if want_variable:
                    with np.load(location(cache, "notes", r["id"], ".npz")) as f:
                        periods = musical_timing(f["timing"])[:,1]
                    if periods.max() < periods.min()*1.04:
                        continue
                selected.append(r)
                used.add(r["group"])
                by_source[r["source"]] += 1
                break
            else:
                raise ValueError(f"{split} cannot supply the specified distinct songs for Q{lo}-{hi}")
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--split", choices=("val","test"), required=True)
    parser.add_argument("--seed", type=int, default=7724)
    args = parser.parse_args()
    root = args.cache
    rows = json.loads((root/"compiled.json").read_text())["records"]
    validation = args.split == "val"
    if validation:
        quotas = [(4,9,2),(9,12,5),(12,14,6),(14,16,5),(16,23,3),(23,34,3)]
    else:
        quotas = [(4,9,16),(9,11,24),(11,13,28),(13,14.5,24),(14.5,16,20),(16,22,22),(22,28,16),(28,36,10)]
    selected = select(rows,args.split,quotas,seed=args.seed,cache=root)
    path = root / ("dev.json" if validation else "test.json")
    with path.open("x") as f:
        json.dump([r["id"] for r in selected], f, indent=2)
    print(path, len(selected), Counter(r["source"] for r in selected))


if __name__ == "__main__":
    main()
