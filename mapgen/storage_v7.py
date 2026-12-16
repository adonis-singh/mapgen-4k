"""One row per recording in a memory-mapped feature shard. All multibyte arrays are little endian."""
from __future__ import annotations

import json
from functools import lru_cache

import numpy as np


def audio_bytes(n):
    return n * 80 + ((n + 3) // 4) * 204


def unpack_features(buf, offset, n):
    def take(dtype, rows, width):
        nonlocal offset
        a = np.frombuffer(buf, dtype, rows * width, offset).reshape(rows, width)
        offset += a.nbytes
        return a
    return take(np.int8, n, 80), take(np.int8, (n + 3) // 4, 204)


@lru_cache(maxsize=64)
def mapped(path):
    return np.memmap(path, dtype="u1", mode="r")


class FeatureBank:
    def __init__(self, cache):
        self.cache = cache
        self.rows = {k: (f.with_suffix(".bin"), offset, n) for f in sorted((cache / "recordings").glob("*.json"))
                     for k, (offset, n) in json.loads(f.read_text()).items()}

    def __getitem__(self, audio):
        path, offset, n = self.rows[audio]
        return unpack_features(mapped(path), offset, n)
