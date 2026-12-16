"""Write the original (unquantised) human charts and Chromaprint signatures once, on CPU."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import subprocess
import time
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml

from .decode_v7 import audio_payload
from .osu import parse_osu
from .prepare_v2 import osu_timing, parse_qua
from .rating_v6 import quaver_4k_rating
from .sm import parse_sm_or_ssc

MAX_SECONDS = 720
SOURCES = ("quaver", "etterna", "osu")


def quaver_maps(root):
    return {m["id"]: m for page in sorted((root / "quaver").glob("*.json"))
            for s in json.loads(page.read_text())["mapsets"]
            for m in s["maps"] if m["game_mode"] == 1 and m["ranked_status"] == 2}


def fingerprint(data):
    pcm = subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-threads", "1",
                          "-i", "pipe:0", "-map", "0:a:0", "-t", str(MAX_SECONDS + 1),
                          "-ac", "1", "-ar", "11025", "-f", "s16le", "-"],
                         input=audio_payload(data), capture_output=True, timeout=90, check=True).stdout
    proc = subprocess.run(["fpcalc", "-format", "s16le", "-rate", "11025", "-channels", "1",
                           "-length", str(MAX_SECONDS), "-json", "-raw", "-"],
                          input=pcm, capture_output=True, timeout=60)
    if proc.returncode:
        raise ValueError(f"Chromaprint: {proc.stderr[:100]!r}")
    fp = json.loads(proc.stdout)["fingerprint"]
    if len(fp) < 70:
        raise ValueError("short fingerprint")
    return np.asarray(fp, np.uint32), len(pcm) / 22050


def location(root, kind, key, suffix):
    return root / kind / key[:2] / (key + suffix)


def save_bytes(path, data):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.part")
        tmp.write_bytes(data)
        tmp.replace(path)


def save_song(root, data, charts, reasons):
    aid = hashlib.sha256(data).hexdigest()[:24]
    try:
        fp, duration = fingerprint(data)
        save_bytes(location(root, "fp", aid, ".u32"), fp.tobytes())
    except (ValueError, subprocess.SubprocessError) as e:
        reasons[type(e).__name__] += len(charts)
        return []
    chart_only = duration > MAX_SECONDS
    metadata = []
    for c in charts:
        notes = sorted(c.pop("notes"))
        timing = c.pop("timing")
        if len(notes) < (8 if c["source"] == "quaver" else 80) or not len(timing):
            reasons["short or untimed"] += 1
            continue
        end_ms = max(max(t, e) for t, _, e in notes)
        if notes[0][0] < 0 or (not chart_only and end_ms > duration * 1000 + 100):
            reasons["outside audio"] += 1
            continue
        if any(not (0 <= lane < 4 and (end == -1 or end > t)) for t, lane, end in notes):
            reasons["malformed note"] += 1
            continue
        qss = quaver_4k_rating(notes)
        q = c.pop("official", None) or qss
        if c["source"] != "quaver" and not 2 <= q <= 55:
            reasons["difficulty"] += 1
            continue
        note_array = np.array(notes, np.int32)
        chart_hash = hashlib.sha256(note_array.tobytes()).hexdigest()[:24]
        cid = hashlib.sha256((aid + chart_hash).encode()).hexdigest()[:24]
        cp = location(root, "notes", cid, ".npz")
        if not cp.exists():
            buf = io.BytesIO()
            np.savez_compressed(buf, notes=note_array, timing=timing)
            save_bytes(cp, buf.getvalue())
        metadata.append(dict(c, id=cid, audio=aid, note_hash=chart_hash, q=q,
                             qss=qss, notes=len(notes), duration=max(duration, end_ms / 1000), chart_only=chart_only,
                             long_notes=int((note_array[:, 2] > 0).sum())))
    if metadata and not chart_only:
        save_bytes(location(root, "audio", aid, ".audio"), data)
    return metadata


def read_osu(folder, reasons):
    for path in sorted(folder.glob("*.mp3")):
        charts = []
        for m in json.loads(path.with_suffix(".json").read_text()):
            try:
                notes = parse_osu(m["content"]).notes
                timing = osu_timing(m["content"])
            except (ValueError, IndexError, ZeroDivisionError) as e:
                reasons[str(e)[:60]] += 1
                continue
            charts.append(dict(source="osu", ref=m["beatmap_id"], title=m["title"],
                               artist=m["artist"], mapper=m["creator"], notes=notes, timing=timing,
                               rating=m["rating"], plays=m["playcount"], ranked=m["approved"] != 4))
        if charts:
            yield path.read_bytes(), charts


def read_etterna(path, reasons):
    meta = json.loads(path.with_suffix(".etterna.json").read_text())
    with zipfile.ZipFile(path) as z:
        folders = defaultdict(dict)
        for name in z.namelist():
            if not name.endswith("/"):
                folders[Path(name).parent][Path(name).name.casefold()] = name
        for folder, files in sorted(folders.items()):
            sims = sorted((n for n in files if n.endswith((".sm", ".ssc"))),
                          key=lambda n: (not n.endswith(".ssc"), n))
            if not sims:
                continue
            sim = sims[0]
            text = z.read(files[sim]).decode("utf-8-sig", "replace")
            charts = []
            parsed = parse_sm_or_ssc(text, is_ssc=sim.endswith(".ssc"))
            # These are corpus selection criteria, not limitations of the chart format.
            eligible = (c for c in parsed if len(c.notes) >= 100 and len(c.timing) <= 64)
            for i, c in enumerate(eligible):
                charts.append(dict(source="etterna", ref=f"{path.stem}/{folder}/{i}",
                                   title=c.title or folder.name, artist=c.artist, mapper=c.credit,
                                   notes=c.notes, timing=c.timing, plays=meta["play_count"],
                                   pack=meta["name"], tags=meta["tags"]))
            if not charts:
                reasons["no supported 4K in folder"] += 1
                continue
            audio = files.get(Path(c.music).name.casefold())
            if not audio:
                songs = [v for k, v in files.items() if k.endswith((".ogg", ".mp3", ".wav", ".flac"))]
                if len(songs) != 1:
                    reasons["ambiguous audio"] += 1
                    continue
                audio = songs[0]
            yield z.read(audio), charts


def read_qp(qp, index, reasons):
    by_audio = defaultdict(list)
    files = {f.casefold(): f for f in qp.namelist()}
    for name in qp.namelist():
        if not name.casefold().endswith(".qua"):
            continue
        try:
            d, notes, timing = parse_qua(qp.read(name).decode("utf-8-sig"))
        except (ValueError, KeyError, yaml.YAMLError, ZeroDivisionError) as e:
            reasons[str(e)[:70]] += 1
            continue
        ref = int(d.get("MapId") or -1)
        if ref not in index:
            reasons["not live ranked 4K"] += 1
            continue
        m = index[ref]
        audio = files.get(str(d["AudioFile"]).casefold())
        if not audio:
            reasons["missing audio"] += 1
            continue
        by_audio[audio].append(dict(source="quaver", ref=ref, title=m["title"], artist=m["artist"],
                                    mapper=m["creator_username"], notes=notes, timing=timing,
                                    official=m["difficulty_rating"], plays=m["play_count"],
                                    md5_match=hashlib.md5(qp.read(name)).hexdigest() == m["md5"]))
    for audio, charts in by_audio.items():
        yield qp.read(audio), charts


def read_quaver(path, reasons):
    index = quaver_maps(path.parent)
    with zipfile.ZipFile(path) as z:
        if path.suffix == ".qp":
            yield from read_qp(z, index, reasons)
        else:
            for name in z.namelist():
                if name.lower().endswith(".qp"):
                    with zipfile.ZipFile(io.BytesIO(z.read(name))) as qp:
                        yield from read_qp(qp, index, reasons)


def process(args):
    source, path, root = args
    out = root / "parts" / f"{source}_{path.stem}.json"
    reasons = Counter()
    read = dict(osu=read_osu, quaver=read_quaver, etterna=read_etterna)[source]
    records = []
    for data, charts in read(path, reasons):
        records.extend(save_song(root, data, charts, reasons))
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".part")
    tmp.write_text(json.dumps(dict(records=records, rejected=reasons)))
    tmp.replace(out)
    return f"{out.name}: {len(records)} charts, {sum(reasons.values())} exclusions {reasons.most_common(3)}"


def pending(raw, cache, rebuild=False):
    for source, entries in [
        ("quaver", list(raw.glob("qua*.zip")) + list(raw.glob("*.qp"))),
        ("osu", [p.parent for p in raw.glob("osu/*/done.json")]),
        ("etterna", [p.with_suffix("").with_suffix(".zip") for p in raw.glob("etterna/*.etterna.json")])
    ]:
        for path in sorted(entries):
            if rebuild or not (cache / "parts" / f"{source}_{path.stem}.json").exists():
                yield source, path, cache


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("-j", type=int, default=6)
    parser.add_argument("--idle", type=float, default=0, help="Idle timeout while receiving new source packs")
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()
    with ProcessPoolExecutor(args.j) as pool:
        last = time.monotonic()
        while True:
            batch = list(pending(args.root / "raw", args.root / "cache", args.rebuild))
            args.rebuild = False
            if not batch:
                if time.monotonic() - last >= args.idle:
                    return
                time.sleep(20)
                continue
            for result in pool.map(process, batch):
                print(result, flush=True)
            last = time.monotonic()


if __name__ == "__main__":
    main()
