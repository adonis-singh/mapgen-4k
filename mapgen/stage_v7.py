"""Stream the corpus into a running Colab extractor and pull its completed feature shards to disk."""
from __future__ import annotations

import argparse
import io
import json
import itertools
import subprocess
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .decode_v7 import audio_payload
from .storage_v7 import audio_bytes


def colab(session, op, *args):
    cmd = ["colab", op, "-s", session, *map(str, args)]
    for attempt in range(4):
        result = subprocess.run(cmd, text=True, capture_output=True)
        if not result.returncode:
            break
        if not any(err in (result.stdout + result.stderr).lower() for err in
                   ("timeout", "timed out", "connection aborted", "502", "503", "504", "429")):
            break
        print(time.strftime("%T"), "transfer interrupted", op, attempt + 1, flush=True)
        time.sleep(2**attempt)
    if result.returncode:
        # Colab errors can include a signed request URL. Do not copy it to persistent logs.
        msg = (result.stdout + result.stderr).split("?")[0][-240:]
        raise RuntimeError(f"colab {op} failed ({result.returncode}): {msg}")
    return result.stdout.strip()


def plan(args):
    """Reserve each recording once, even with multiple extraction machines."""
    cache = args.cache
    queue = cache / "queue"
    queue.mkdir(exist_ok=True, parents=True)
    used = {Path(p).stem for q in queue.glob("*.txt") for p in q.read_text().splitlines()}
    data = json.loads((cache / "compiled.json").read_text())
    priority = {}
    benchmark = {k for name in ("dev.json", "test.json") for k in json.loads((cache/name).read_text())}
    for c in data["records"]:
        aid = c["audio"]
        if aid in used or c["chart_only"] or c["split"] == "playtest":
            continue
        rank = (c["id"] not in benchmark, c["source"] != "quaver", not 9 <= c["q"] <= 16,
                c["source"] == "etterna", -c["quality"], abs(c["q"] - 12), aid)
        if aid not in priority or rank < priority[aid]:
            priority[aid] = rank
    keys = sorted(priority, key=priority.get)
    if args.fraction < 1:
        keys = [k for k in keys if int(k[:8], 16)/2**32 < args.fraction]
    start = max((int(p.stem[len(args.prefix):]) for p in queue.glob(args.prefix + "*.txt")), default=-1)+1
    index = start
    size, names = 0, []
    for k in keys:
        name = f"audio/{k[:2]}/{k}.audio"
        n = (cache / name).stat().st_size
        if names and size + n > args.mib * 1024**2:
            (queue / f"{args.prefix}{index:05}.txt").write_text("".join(names))
            size, names = 0, []
            index += 1
        names.append(name + "\n")
        size += n
    if names:
        (queue / f"{args.prefix}{index:05}.txt").write_text("".join(names))
    print("reserved", len(keys), "recordings in", index-start+bool(names), "shards")


def send(args):
    cache = args.cache
    queue = cache / "queue"
    queue.mkdir(exist_ok=True, parents=True)
    jobs = sorted(queue.glob(args.prefix + "*.txt"))
    pending = iter(q for q in jobs if not q.with_suffix(".sent").exists())

    def upload(txt):
        local = txt.with_suffix(".tar")
        names = txt.read_text().splitlines()
        with tarfile.open(local, "w") as tf:
            for path in names:
                data = audio_payload((cache / path).read_bytes())
                member = tarfile.TarInfo(path)
                member.size = len(data)
                tf.addfile(member, io.BytesIO(data))
        size = local.stat().st_size
        colab(args.session, "upload", local, f"/content/{txt.stem}.piece")
        local.unlink()
        return txt.stem, size, len(names)

    count = 0
    with ThreadPoolExecutor(args.workers) as pool:
        while count < args.max_groups:
            paths = list(itertools.islice(pending, args.workers))
            if not paths:
                return
            while args.ahead:
                backlog = sum(1 for p in queue.glob(args.prefix+"*.sent")
                              if not (cache/"recordings"/(p.stem+".json")).exists())
                if backlog < args.ahead:
                    break
                time.sleep(45)
            start = time.monotonic()
            batch = list(pool.map(upload, paths))
            # Publish one tiny receipt only after every large upload has finished.
            receipt = paths[-1].with_suffix(".ready")
            receipt.write_text(json.dumps(batch))
            colab(args.session, "upload", receipt, f"/content/{args.incoming}/{receipt.name}")
            receipt.unlink()
            for path in paths:
                path.with_suffix(".sent").touch()
            count += 1
            last = time.monotonic()
            print(time.strftime("%T"), batch[-1][0], sum(n for _, _, n in batch), "songs",
                  round(sum(s for _, s, _ in batch) / 1e6 / (last - start), 2), "MB/s", flush=True)


def collect(args):
    root = args.cache / "recordings"
    root.mkdir(exist_ok=True, parents=True)
    last = time.monotonic()
    count = 0
    while count < args.max_groups:
        names = colab(args.session, "ls", "/content/recordings").splitlines()
        work = [n for n in names if n.endswith(".json") and not (root / n).exists()]
        if not work:
            if time.monotonic() - last >= args.idle:
                return
            time.sleep(35)
            continue
        for name in work:
            start = time.monotonic()
            meta = root / name
            binary = meta.with_suffix(".bin")
            mt, bt = meta.with_suffix(".index-part"), binary.with_suffix(".bin-part")
            colab(args.session, "download", "/content/recordings/" + name, mt)
            colab(args.session, "download", "/content/recordings/" + binary.name, bt)
            mapping = json.loads(mt.read_text())
            pos, n = max(mapping.values())
            size = pos + audio_bytes(n)
            if size != bt.stat().st_size:
                raise IOError(f"Truncated feature shard {binary.name}")
            bt.replace(binary)
            mt.replace(meta)
            last = time.monotonic()
            count += 1
            print(time.strftime("%T"), name, len(mapping), "songs",
                  round(size / 1e6 / (last - start), 2), "MB/s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("op", choices=["plan", "send", "collect"])
    parser.add_argument("cache", type=Path)
    parser.add_argument("session", nargs="?")
    parser.add_argument("--fraction", type=float, default=1.)
    parser.add_argument("--ahead", type=int, default=240, help="Maximum outstanding feature shards")
    parser.add_argument("--incoming", default="incoming")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--mib", type=int, default=45)
    parser.add_argument("--prefix", default="s")
    parser.add_argument("--max-groups", type=int, default=10000)
    parser.add_argument("--idle", type=int, default=0)
    args = parser.parse_args()
    if args.op != "plan" and not args.session:
        parser.error("A Colab session is required for transfers")
    {"send": send, "collect": collect, "plan": plan}[args.op](args)


if __name__ == "__main__":
    main()
