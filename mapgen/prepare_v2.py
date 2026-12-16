"""Build a versioned training corpus from local Quaver maps and downloaded osu sets."""

import argparse
import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import yaml
import soundfile
import sqlite3

from . import config as C
from .osu import parse_osu
from .rhythm import (
    SCHEMA,
    audio_context,
    encode_chart,
    reference_hands,
    rhythm_features,
    timing_array,
    TOKEN_STATES,
)

CACHE = C.DATA / "v2"


class LOADER(getattr(yaml, "CSafeLoader", yaml.SafeLoader)):
    pass


def _quaver_tag(loader, suffix, node):
    if isinstance(node, yaml.MappingNode):
        return loader.construct_mapping(node)
    if isinstance(node, yaml.SequenceNode):
        return loader.construct_sequence(node)
    return loader.construct_scalar(node)


LOADER.add_multi_constructor("!", _quaver_tag)


def parse_qua(text, human_only=True):
    doc = yaml.load(text, Loader=LOADER)
    if doc.get("Mode") != "Keys4" or (
        human_only and str(doc.get("Creator", "")).lower() == "mapgen"
    ):
        raise ValueError("not a human 4K chart")
    notes = [
        (int(n.get("StartTime", 0)), int(n["Lane"]) - 1, int(n.get("EndTime") or -1))
        for n in doc["HitObjects"]
    ]
    signature = {"Quadruple": 4, "Triple": 3}
    points = [
        (p.get("StartTime", 0), 60000 / p["Bpm"], signature.get(p.get("Signature"), 4))
        for p in doc["TimingPoints"]
    ]
    return doc, notes, timing_array(points)


def osu_timing(text):
    section = ""
    points = []
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("["):
            section = line
        elif section == "[TimingPoints]" and line and not line.startswith("//"):
            parts = line.split(",")
            if float(parts[1]) > 0 and (len(parts) < 7 or int(parts[6]) == 1):
                points.append(
                    (
                        float(parts[0]),
                        float(parts[1]),
                        int(parts[2]) if len(parts) > 2 else 4,
                    )
                )
    return timing_array(points)


def style_features(times, tokens):
    states = TOKEN_STATES[tokens]
    n_notes = (states > 0).sum()
    seconds = max(1, (times[-1] - times[0]) / 1000)
    repeat = ((states[1:] > 0) & (states[:-1] > 0)).sum()
    # Event density and explicit global style controls. No target-derived local intensity.
    return np.array(
        [
            np.log1p(len(times) / seconds),
            n_notes / len(times),
            (states == 2).sum() / max(1, n_notes),
            repeat / max(1, n_notes),
        ],
        dtype=np.float32,
    )


def add_chart(notes, timing, audio, info, cache, records):
    times, tokens, ends, durations = encode_chart(notes, timing)
    if len(times) < 64:
        raise ValueError("fewer than 64 events")
    chart_hash = hashlib.sha256(
        np.asarray(sorted(notes), dtype=np.int64).tobytes()
        + timing.tobytes()
        + audio.encode()
    ).hexdigest()[:24]
    if chart_hash in records:
        records[chart_hash].update(info)
        return
    mel = np.load(cache / f"{audio}.npy", mmap_mode="r")
    if times[-1] >= len(mel) * 10 or ends.max() > len(mel) * 10 + 50:
        raise ValueError("notes extend beyond audio")
    context = audio_context(mel, times, timing).astype(np.float16)
    np.save(cache / f"{chart_hash}.context.npy", context)
    np.savez(
        cache / f"{chart_hash}.npz",
        times=times,
        tokens=tokens,
        ends=ends,
        durations=durations,
        timing=timing,
        hands=reference_hands(times, tokens, ends, timing),
        rhythm=rhythm_features(times, timing, times),
        style=style_features(times, tokens),
    )
    records[chart_hash] = {
        **info,
        "id": chart_hash,
        "audio": audio,
        "events": len(times),
        "frames": len(mel),
        "style": style_features(times, tokens).tolist(),
    }


def cache_audio(source, cache, device):
    from .audio import load_audio, melspec

    wav = load_audio(source)
    # Hash decoded mono samples: identical recordings in different sets share a split.
    identity = hashlib.sha256(wav.tobytes()).hexdigest()[:24]
    path = cache / f"{identity}.npy"
    if not path.exists():
        np.save(path, melspec(wav, device))
    return identity


def split_records(records):
    """Group both exact audio duplicates and normalized artist/title matches."""
    import re

    parent = {}

    def find(key):
        parent.setdefault(key, key)
        if parent[key] != key:
            parent[key] = find(parent[key])
        return parent[key]

    def normalize(value):
        return re.sub(r"[^\w]", "", value.casefold())

    for record in records:
        audio = "audio:" + record["audio"]
        title = (
            "song:"
            + normalize(record.get("artist", ""))
            + ":"
            + normalize(record.get("title", ""))
        )
        if title != "song::":
            a, b = find(audio), find(title)
            parent[max(a, b)] = min(a, b)
        else:
            find(audio)
    groups = sorted(
        {find("audio:" + r["audio"]) for r in records},
        key=lambda g: hashlib.sha256(g.encode()).hexdigest(),
    )
    if len(groups) < 3:
        raise ValueError("need at least three distinct songs for train/val/test")
    n = max(1, round(len(groups) * 0.1))
    assignment = {
        g: "test" if i < n else "val" if i < 2 * n else "train"
        for i, g in enumerate(groups)
    }
    for record in records:
        record["group"] = find("audio:" + record["audio"])
        record["split"] = assignment[record["group"]]
    return records


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--songs-dir",
        type=Path,
        default=Path.home() / ".local/share/Steam/steamapps/common/Quaver/Songs",
    )
    ap.add_argument("--raw-dir", type=Path, default=C.RAW)
    ap.add_argument("--cache", type=Path, default=CACHE)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    index = args.cache / "index.json"
    records = (
        {r["id"]: r for r in json.loads(index.read_text())["charts"]}
        if index.exists()
        else {}
    )
    errors = []
    audio_ids = {}
    ratings = {}
    database = args.songs_dir.parent / "quaver.db"
    if database.exists():
        with sqlite3.connect(database.as_uri() + "?mode=ro", uri=True) as connection:
            ratings = {
                str((args.songs_dir / directory / name).resolve()): float(rating)
                for directory, name, rating in connection.execute(
                    "select Directory,Path,Difficulty10X from Map"
                )
                if rating is not None
            }
    for path in sorted(args.songs_dir.rglob("*.qua")):
        try:
            doc, notes, timing = parse_qua(path.read_text(encoding="utf-8-sig"))
            source = (path.parent / doc["AudioFile"]).resolve()
            if not source.is_relative_to(path.parent.resolve()):
                raise ValueError("audio outside chart folder")
            if source not in audio_ids:
                audio_ids[source] = cache_audio(source, args.cache, args.device)
            add_chart(
                notes,
                timing,
                audio_ids[source],
                {
                    "title": doc.get("Title", ""),
                    "artist": doc.get("Artist", ""),
                    "creator": doc.get("Creator", ""),
                    "quaver_rating": ratings.get(str(path.resolve())),
                    "source": str(path),
                    "audio_path": str(source),
                },
                args.cache,
                records,
            )
        except (
            ValueError,
            KeyError,
            OSError,
            TypeError,
            yaml.YAMLError,
            soundfile.LibsndfileError,
        ) as error:
            errors.append({"source": str(path), "reason": str(error)})
    for path in sorted(args.raw_dir.glob("*.osz")):
        try:
            metadata = json.loads(path.with_suffix(".json").read_text())
            allowed = {b["id"] for b in metadata["beatmaps"]}
            with zipfile.ZipFile(path) as archive:
                names = {n.replace("\\", "/").casefold(): n for n in archive.namelist()}
                for name in archive.namelist():
                    if not name.lower().endswith(".osu"):
                        continue
                    try:
                        text = archive.read(name).decode("utf-8-sig", errors="replace")
                        chart = parse_osu(text)
                        if chart.beatmap_id not in allowed:
                            continue
                        timing = osu_timing(text)
                        audio_name = names[
                            chart.audio_filename.replace("\\", "/").casefold()
                        ]
                        source = str(path) + ":" + audio_name
                        if source not in audio_ids:
                            audio_ids[source] = cache_audio(
                                io.BytesIO(archive.read(audio_name)),
                                args.cache,
                                args.device,
                            )
                        add_chart(
                            chart.notes,
                            timing,
                            audio_ids[source],
                            {
                                "title": metadata["title"],
                                "artist": metadata["artist"],
                                "source": str(path) + ":" + name,
                                "archive": str(path),
                                "audio_member": audio_name,
                            },
                            args.cache,
                            records,
                        )
                    except (
                        ValueError,
                        KeyError,
                        IndexError,
                        OSError,
                        soundfile.LibsndfileError,
                    ) as error:
                        errors.append(
                            {"source": str(path) + ":" + name, "reason": str(error)}
                        )
        except (ValueError, OSError, zipfile.BadZipFile) as error:
            errors.append({"source": str(path), "reason": str(error)})
        print(f"{path.stem}: {len(records)} charts", flush=True)
    charts = split_records(list(records.values()))
    payload = {"schema": SCHEMA, "charts": charts, "errors": errors}
    temporary = index.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2))
    temporary.replace(index)
    for split in ("train", "val", "test"):
        subset = [r for r in charts if r["split"] == split]
        print(
            f"{split}: {len(subset)} charts, {len({r['group'] for r in subset})} songs"
        )
    print(f"{len(errors)} skipped inputs; reasons in {index}")


if __name__ == "__main__":
    main()
