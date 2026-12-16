"""Acquire public 4K sources. Keep only the matching charts and audio from osu!."""
from __future__ import annotations

import argparse
import json
import subprocess
import tarfile
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import sleep

from .download_etterna import _download_pack, fetch_pack_catalog, select_stratified_packs

OSU = ("https://huggingface.co/datasets/project-riz/osu-beatmaps/resolve/"
       "b82117a5de13b7df5290482aed7cffc49cb76e6d/original/data-{:06}.tar")
# Public four-part 4K archive from the Quaver "All Ranked" playlist (1297).
RANKED_ARCHIVES = ("1nY_-ClGyb9s26zAEHsepnS34MdD8_E6f", "1-Lp7D-YIehW5ShyYzPhi2hBGBzUDWUWz",
                   "1sysv_vAhw2CMdQaAC54NePz74LkyJWv8", "1tCdqBYUL0o1efZktCvK7zWehp5C_Ya9K")
QUAVER = "https://api.quavergame.com/v2/mapset/search?ranked_status=2&mode=1&limit=50&page={}"


def download(url, path):
    subprocess.run(["curl", "-fsSL", "--retry", "5", "--connect-timeout", "20",
                    "--speed-limit", "1000", "--speed-time", "50", "-o", str(path), url],
                   check=True)


def osu_shard(root, i):
    out = root / "osu" / f"{i:03}"
    done = out / "done.json"
    if done.exists():
        return json.loads(done.read_text())
    out.mkdir(parents=True, exist_ok=True)
    src = root / f"osu{i}.tar"
    if not src.exists():
        part = src.with_suffix(".part")
        download(OSU.format(i), part)
        part.rename(src)
    counts = dict(shard=i, charts=0, songs=0)
    with tarfile.open(src, "r:") as tf:
        selected = {}
        for member in tf:
            key = Path(member.name).stem
            if member.name.endswith(".json"):
                data = json.load(tf.extractfile(member))
                maps = [m for m in data["beatmaps"] if int(m["mode"]) == 3 and
                        float(m["diff_size"]) == 4 and int(m["approved"]) in (1, 2, 4)]
                if maps:
                    selected[key] = maps
            elif key in selected:
                maps = selected.pop(key)
                (out / f"{key}.mp3").write_bytes(tf.extractfile(member).read())
                (out / f"{key}.json").write_text(json.dumps(maps))
                counts["charts"] += len(maps)
                counts["songs"] += 1
    if selected:
        raise ValueError(f"{src} missing audio for {list(selected)}")
    done.write_text(json.dumps(counts))
    src.unlink()
    return counts


def quaver_catalog(root):
    folder = root / "quaver"
    folder.mkdir(exist_ok=True)
    for i in range(1000):
        dest = folder / f"{i:04}.json"
        if not dest.exists():
            tmp = dest.with_suffix(".part")
            download(QUAVER.format(i), tmp)
            sleep(0.9)
            page = json.loads(tmp.read_text())
            tmp.rename(dest)
        else:
            page = json.loads(dest.read_text())
        print(i, len(page["mapsets"]), flush=True)
        if len(page["mapsets"]) < 50:
            break


def ranked_archives(root):
    for i, file_id in enumerate(RANKED_ARCHIVES, 1):
        path = root / f"qua{i}.zip"
        if path.exists():
            continue
        tmp = path.with_suffix(".part")
        download(f"https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t", tmp)
        with zipfile.ZipFile(tmp) as z:
            print(i, len(z.namelist()), flush=True)
        tmp.rename(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=("osu", "etterna", "quaver"))
    parser.add_argument("root", type=Path)
    parser.add_argument("-j", type=int, default=3)
    args = parser.parse_args()
    root = args.root
    root.mkdir(exist_ok=True, parents=True)
    if args.source == "quaver":
        quaver_catalog(root)
        ranked_archives(root)
        return
    with ThreadPoolExecutor(args.j) as pool:
        if args.source == "osu":
            jobs = [pool.submit(osu_shard, root, i) for i in range(205)]
        else:
            catalog = root / "etterna.json"
            if not catalog.exists():
                catalog.write_text(json.dumps(fetch_pack_catalog(100)))
            packs = json.loads(catalog.read_text())
            packs = select_stratified_packs(packs, 1000000, 6.5, 26, 100000)
            packs.sort(key=lambda p: (float(p["overall"]) > 20, -int(p["play_count"])))
            (root / "etterna").mkdir(exist_ok=True)
            jobs = [pool.submit(_download_pack, p, root / "etterna") for p in packs]
        errors = 0
        for i, job in enumerate(jobs):
            try:
                res = job.result()
                if isinstance(res, tuple) and not res[0]:
                    errors += 1
                print(i, res, flush=True)
            except (subprocess.CalledProcessError, tarfile.ReadError) as e:
                errors += 1
                print(i, e, flush=True)
        if errors:
            raise RuntimeError(f"{errors} failed downloads")


if __name__ == "__main__":
    main()
