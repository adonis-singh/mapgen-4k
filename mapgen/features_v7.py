"""Batched Demucs and CQT extraction to immutable, memory-mappable feature shards."""
from __future__ import annotations

import argparse
import json
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from .audio_v7 import SpectralFeatures
from .decode_v7 import decode


def batches(shard, song_batch, pool):
    with tarfile.open(shard, "r:") as tf:
        pending = []
        for obj in tf:
            if not obj.isfile():
                continue
            pending.append((Path(obj.name).stem, pool.submit(decode, tf.extractfile(obj).read())))
            if len(pending) >= song_batch * 2:
                yield [(aid, f.result()) for aid, f in pending[:song_batch]]
                del pending[:song_batch]
        while pending:
            yield [(aid, f.result()) for aid, f in pending[:song_batch]]
            del pending[:song_batch]


def process_shard(shard, out, args, pool, extractor):
    path = out / (shard.stem + ".bin")
    meta = path.with_suffix(".json")
    tmp = path.with_suffix(".part")
    start = time.monotonic()
    stats = {}
    seconds = 0
    with tmp.open("wb") as file:
        for batch in batches(shard, args.songs, pool):
            wavs = [x for k, x in batch]
            feats = extractor(wavs)
            for (aid, wav), arrays in zip(batch, feats, strict=True):
                stats[aid] = [file.tell(), len(arrays[0])]
                seconds += wav.shape[1] / 44100
                for a in arrays:
                    file.write(a.tobytes())
            elapsed = time.monotonic() - start
            print(shard.stem, len(stats), round(elapsed, 2), round(seconds / elapsed, 1),
                  "x real time", round(torch.cuda.max_memory_reserved() / 1e9, 2), "GB", flush=True)
    tmp.replace(path)
    tmp.write_text(json.dumps(stats))
    tmp.replace(meta)
    if args.consume:
        shard.unlink()


def accept_uploads(incoming, out, accepted):
    # The uploader verifies the receipt after writing it. Leave it in place
    # until both sides are finished, even when the extractor has caught up.
    for receipt in sorted(set(incoming.glob("*.ready")) - accepted):
        for name, size, _ in json.loads(receipt.read_text()):
            path = incoming / (name + ".tar")
            piece = incoming.parent / (name + ".piece")
            if not path.exists() and not (out / (name + ".json")).exists():
                if piece.stat().st_size != size:
                    raise IOError(f"Truncated staged tar: {piece}")
                piece.replace(path)
        accepted.add(receipt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("incoming", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--songs", type=int, default=4)
    parser.add_argument("--chunks", type=int, default=16)
    parser.add_argument("--wait", type=float, default=0, help="Idle timeout while receiving more shards")
    parser.add_argument("--consume", action="store_true", help="Remove staged tar copies after writing features")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    extractor = SpectralFeatures(chunks=args.chunks)
    last = time.monotonic()
    accepted = set()
    with ThreadPoolExecutor(2) as pool:
        while True:
            accept_uploads(args.incoming, args.out, accepted)
            work = sorted(p for p in args.incoming.glob("*.tar")
                          if not (args.out / (p.stem + ".json")).exists())
            if not work:
                if time.monotonic() - last >= args.wait or (args.incoming / "finished").exists():
                    return
                time.sleep(2)
                continue
            process_shard(work[0], args.out, args, pool, extractor)
            last = time.monotonic()


if __name__ == "__main__":
    main()
