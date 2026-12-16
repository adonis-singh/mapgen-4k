"""Group transcodes, edits, duplicate charts and alternate difficulties before any fitting."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .corpus_v7 import fingerprint, location, save_bytes


def normal(text):
    return re.sub(r"[\W_]", "", unicodedata.normalize("NFKC", str(text)).casefold())


def fingerprint_matches(a, b, delta):
    """Check time-aligned bit agreement for at least 18 seconds of non-constant music."""
    x = a[max(0, -delta):]
    y = b[max(0, delta):]
    n = min(len(x), len(y))
    if n < 144:
        return False
    errors = np.bitwise_count(x[:n] ^ y[:n])
    run = np.r_[0, errors.cumsum(dtype=np.int64)]
    sums = run[144:] - run[:-144]
    best = int(sums.argmin())
    return sums[best] < 144 * 5 and len(np.unique(x[best:best + 144])) >= 72


def acoustic_pairs(fps):
    """Inverted index of rare landmarks. Verify candidate offsets against full fingerprints."""
    if len(fps) < 2:
        return
    anchors = []
    for i, fp in enumerate(fps):
        # Keep a deterministic eighth of 32-bit subfingerprints, independent of song start.
        idx = np.flatnonzero(fp * np.uint32(2654435761) < 2**29).astype(np.uint64)
        anchors.append((fp[idx].astype(np.uint64) << 32) | (i << 14) | idx)
    table = np.concatenate(anchors)
    table.sort()
    keys = table >> 32
    starts = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1], True])
    sizes = np.diff(starts)
    useful = (sizes > 1) & (sizes <= 12)
    table = table[np.repeat(useful, sizes)]
    if not len(table):
        return
    songs = (table >> 14) & ((1 << 18) - 1)
    times = (table & 16383).astype(np.int32)
    keys = table >> 32
    votes = []
    for k in range(1, min(12, len(table))):
        i = np.flatnonzero((keys[:-k] == keys[k:]) & (songs[:-k] != songs[k:]))
        pair = songs[i] * len(fps) + songs[i+k]
        votes.append((pair << 14) + (8192 + times[i+k] - times[i]).astype(np.uint64))
    if not votes:
        return
    keys, counts = np.unique(np.concatenate(votes), return_counts=True)
    by_pair = defaultdict(list)
    for code, count in zip(keys[counts >= 3], counts[counts >= 3]):
        pair, delta = divmod(int(code), 16384)
        by_pair[pair].append((int(count), delta - 8192))
    for pair, options in by_pair.items():
        i, j = divmod(pair, len(fps))
        for _, delta in sorted(options, reverse=True)[:3]:
            if fingerprint_matches(fps[i], fps[j], delta):
                yield i, j, delta
                break


def reserved_audio(qp_dir, cache):
    tracks = {}
    for path in sorted(qp_dir.glob("*.qp")):
        with zipfile.ZipFile(path) as qp:
            data = qp.read("audio.mp3")
        aid = hashlib.sha256(data).hexdigest()[:24]
        if aid in tracks:
            continue
        tracks[aid] = path.stem.split(" (v6-")[0]
        fp, _ = fingerprint(data)
        save_bytes(location(cache, "fp", aid, ".u32"), fp.tobytes())
        save_bytes(location(cache, "audio", aid, ".audio"), data)
    return tracks


def partition(records, cache, reserved, previous=None):
    audio = sorted({r["audio"] for r in records}.union(reserved))
    parent = dict(zip(audio, audio))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        a, b = find(a), find(b)
        if a != b:
            parent[max(a, b)] = min(a, b)

    aliases = {}
    titles = {normal(v): k for k, v in reserved.items()}
    for r in records:
        a = r["audio"]
        artist, title = normal(r["artist"]), normal(r["title"])
        if title in titles:
            union(a, titles[title])
        if title and artist and title != "unknown" and artist != "unknown":
            union(a, aliases.setdefault((artist, title), a))
        union(a, aliases.setdefault(r["note_hash"], a))

    fps = [np.fromfile(location(cache, "fp", a, ".u32"), np.uint32) for a in audio]
    matches = []
    for i, j, offset in acoustic_pairs(fps):
        if find(audio[i]) != find(audio[j]):
            matches.append([audio[i], audio[j], offset])
        union(audio[i], audio[j])
    held = {find(k) for k in reserved}
    labels = defaultdict(set)
    if previous is not None:
        for record in previous["records"]:
            aid = record["audio"]
            if aid in parent:
                # A partially ingested recording must keep its original split when new editions arrive.
                labels[find(aid)].add(record["split"])
    conflicts = {k: sorted(v) for k, v in labels.items() if len(v) > 1}
    if conflicts:
        print("Linked groups from earlier splits:", len(conflicts),
              "excluded from evaluation when training exposure is possible", flush=True)
    for r in records:
        group = find(r["audio"])
        r["group"] = group
        score = int(hashlib.sha256(("mapgen7/" + group).encode()).hexdigest()[:8], 16) % 1000
        old = labels[group]
        if group in held or "playtest" in old:
            r["split"] = "playtest"
        elif old:
            r["split"] = "train" if "train" in old else "val" if "val" in old else "test"
        else:
            r["split"] = "test" if score < 30 else "val" if score < 60 else "train"
    return matches, conflicts


def quality(c):
    if c["source"] == "quaver":
        return 1.0
    plays = min(1., np.log1p(c["plays"]) / 12)
    if c["source"] == "osu":
        return .72 + .08 * c["ranked"] + .10 * plays + .09 * np.clip(c["rating"] / 10, 0, 1)
    return .60 + .20 * plays


def same_arrangement(a, b):
    # Encoders and different lead-in trims can shift all timestamps by the same amount.
    if not np.array_equal(a[:, 1], b[:, 1]):
        return False
    if not np.array_equal(a[:, 2] > 0, b[:, 2] > 0):
        return False
    offset = a[:, 0] - b[:, 0]
    shift = np.median(offset)
    tail = a[:, 2] > 0
    return (np.max(np.abs(offset-shift)) <= 2 and
            np.max(np.abs(a[tail, 2] - b[tail, 2] - shift), initial=0) <= 2)


def arrangements(records, cache):
    groups = defaultdict(list)
    for r in records:
        groups[(r["group"], r["notes"], r["long_notes"])].append(r)
    for group in groups.values():
        if len(group) == 1:
            yield group[0]
            continue
        kept = []
        for r in sorted(group, key=lambda x: (-x["quality"], x["id"])):
            with np.load(location(cache, "notes", r["id"], ".npz")) as f:
                notes = f["notes"]
            if not any(same_arrangement(notes, other) for other in kept):
                kept.append(notes)
                yield r


def build_index(cache, qp_dir, freeze=None):
    records, exclusions = [], Counter()
    for path in sorted((cache / "parts").glob("*.json")):
        data = json.loads(path.read_text())
        records.extend(data["records"])
        exclusions.update(data["rejected"])
    reserved = reserved_audio(qp_dir, cache)
    for c in records:
        c["quality"] = float(quality(c))
    previous = json.loads(freeze.read_text()) if freeze is not None else None
    matches, conflicts = partition(records, cache, reserved, previous)
    # A byte-identical chart can appear in converted sets or several different packs.
    by_chart = {c["note_hash"]: c for c in sorted(records, key=lambda x: (x["quality"], x["id"]))}
    exclusions["duplicate chart"] += len(records) - len(by_chart)
    records = sorted(arrangements(by_chart.values(), cache), key=lambda c: c["id"])
    exclusions["transcoded arrangement"] += len(by_chart) - len(records)
    summary = dict(charts=len(records), songs=len({r["audio"] for r in records}),
                   groups=len({r["group"] for r in records}), acoustic_merges=len(matches),
                   sources=Counter(r["source"] for r in records),
                   splits=Counter(r["split"] for r in records),
                   q9_16=Counter(r["split"] for r in records if 9 <= r["q"] <= 16))
    print(json.dumps(summary, indent=2))
    tmp = cache / "index.part"
    tmp.write_text(json.dumps(dict(records=records, reserved=reserved, summary=summary,
                                  acoustic_merges=matches, linked_splits=conflicts, exclusions=exclusions)))
    tmp.replace(cache / "index.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--holdout", type=Path, required=True)
    parser.add_argument("--freeze", type=Path, help="Manifest already used by a training phase")
    args = parser.parse_args()
    build_index(args.cache, args.holdout, args.freeze)
