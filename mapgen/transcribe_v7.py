"""Frozen polyphonic note and onset transcription, plus 5 ms transient strength."""
from __future__ import annotations

import argparse
import hashlib
import io
import os
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import onnxruntime as ort
import soxr
from .corpus_v7 import location, save_bytes
from .decode_v7 import decode
from .signal_ops import uniform_filter1d

BASIC_PITCH = ("https://raw.githubusercontent.com/spotify/basic-pitch/"
               "fa5997af0a8210982619003269994a1be25eddf3/basic_pitch/saved_models/icassp_2022/nmp.onnx")
MODEL_SHA256 = "2c3c1d144bfa61ad236e92e169c13535c880469a12a047d4e73451f2c059a0ec"


@lru_cache(maxsize=2)
def basic_pitch(weights, threads=None):
    path = weights / "nmp.onnx"
    if not path.exists():
        with urlopen(BASIC_PITCH, timeout=60) as r:
            save_bytes(path, r.read())
    if hashlib.sha256(path.read_bytes()).hexdigest() != MODEL_SHA256:
        raise ValueError(f"Incorrect Basic Pitch model at {path}")
    if threads is None:
        threads = max(1, int(os.environ.get("OMP_NUM_THREADS", "1")))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])


def transcribe(mono, sr, weights, *, threads=None, mono_22k=None):
    """Pool notes by mean, attacks by max. Derive releases from consecutive sustain probabilities."""
    x = soxr.resample(mono, sr, 22050) if mono_22k is None else mono_22k
    n, overlap, hop = 43844, 15, 43844 - 30 * 256
    frames = int(np.ceil(len(x) / hop))
    padded = np.pad(x, (overlap * 256, n))
    views = np.lib.stride_tricks.sliding_window_view(padded, n)[::hop][:frames]
    session = basic_pitch(weights, threads)
    parts = []
    for i in range(0, frames, 32):
        sustain, attack = session.run(["StatefulPartitionedCall:1", "StatefulPartitionedCall:2"],
                                      {"serving_default_input_2:0": np.ascontiguousarray(views[i:i+32, :, None])})
        parts.append(np.stack([sustain, attack], axis=2)[:, overlap:-overlap].reshape(-1, 2, 88))
    probs = np.concatenate(parts)
    t25 = int(np.ceil(len(mono) * 25 / sr))
    # Align to the centre of each 40 ms frame, including the fractional hop across model windows.
    bounds = np.maximum(0, np.rint((np.arange(t25) - .5) * 22050 * 142 / (25 * hop))).astype(np.int32)
    ends = np.r_[bounds[1:], len(probs)]
    total = np.add.reduceat(probs[:, 0], bounds, axis=0)
    mean = total / (ends - bounds)[:, None]
    attack = np.maximum.reduceat(probs[:, 1], bounds, axis=0)
    return np.rint(255 * np.column_stack((mean, attack)).clip(0, 1)).astype(np.uint8)


def flux_200(mono, sr):
    import torch
    x = soxr.resample(mono, sr, 16000)
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(x, 256), 512)[::80]
    win = np.hanning(512).astype(np.float32)
    result = np.zeros(len(windows), dtype=np.float32)
    for i in range(2, len(windows), 4096):
        w = torch.from_numpy(windows[i-2:i+4096] * win)
        spec = np.log1p(3 * torch.fft.rfft(w, dim=-1).abs().numpy())
        result[i:i+4096] = np.maximum(spec[2:] - spec[:-2], 0).mean(axis=-1)
    result = np.maximum(result - uniform_filter1d(result, 45), 0)
    return result / (uniform_filter1d(result, 400) + 0.1 * result.mean() + 1e-7)


def extract_acoustics(mono, sr, weights, *, mono_22k=None, threads=None):
    return dict(
        piano=transcribe(mono, sr, weights, threads=threads, mono_22k=mono_22k),
        flux=flux_200(mono, sr).astype(np.float16),
    )


def process(path):
    cache = path.parents[2]
    out = location(cache, "pitch", path.stem, ".npz")
    samples = decode(path.read_bytes()).mean(0)
    data = extract_acoustics(samples, 44100, cache.parent / "weights")
    buf = io.BytesIO()
    np.savez_compressed(buf, **data)
    save_bytes(out, buf.getvalue())
    return len(samples) / 44100


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("-j", type=int, default=6)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    clock = time.monotonic()
    elapsed_audio = 0
    count = 0
    with ProcessPoolExecutor(args.j) as pool:
        while True:
            batch = [p for p in sorted(args.cache.glob("audio/*/*.audio"))
                     if not location(args.cache, "pitch", p.stem, ".npz").exists()]
            if args.limit:
                batch = batch[:args.limit - count]
            if not batch:
                break
            for seconds in pool.map(process, batch):
                count += 1
                elapsed_audio += seconds
                if count % 50 == 0 or count <= 3:
                    print(count, round(time.monotonic() - clock, 2),
                          round(elapsed_audio / (time.monotonic() - clock), 1), "x realtime", flush=True)


if __name__ == "__main__":
    main()
