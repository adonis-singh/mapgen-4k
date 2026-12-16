"""Read local Quaver 4K no-mod results and aggregate judgements into played time windows."""
from __future__ import annotations

import argparse
import base64
import collections
import gzip
import io
import json
import lzma
from pathlib import Path
import sqlite3

import numpy as np

from .prepare_v2 import parse_qua
from .rating_v7 import rating_profile


def string(stream):
    length, shift = 0, 0
    while True:
        byte = stream.read(1)[0]
        length |= (byte & 127) << shift
        if byte < 128:
            return stream.read(length)
        shift += 7


def read_edges(path, checksum):
    """Quaver API Replay v0.0.3, binary header and LZMA-compressed time|keymask frames."""
    f = io.BytesIO(path.read_bytes())
    version = string(f)
    if version != b"0.0.3" or string(f).decode() != checksum:
        raise ValueError(f"{path.name}: unsupported replay version or chart checksum mismatch")
    for _ in range(3):
        string(f)
    # time played, mode, modifiers, score/accuracy/combo, seven judgement counts, pauses, seed
    f.read(8+4+8+12+7*4+8)
    data = lzma.decompress(f.read(), format=lzma.FORMAT_ALONE)
    previous = 0
    keys = [[] for _ in range(4)]
    for row in data.rstrip(b",").split(b","):
        t, state = map(int, row.split(b"|"))
        for lane in range(4):
            if (state & ~previous) & (1 << lane):
                keys[lane].append(t)
        previous = state
    return keys, t


def window_report(qua, replay, row):
    doc, notes, timing = parse_qua(qua.read_text(encoding="utf-8-sig"), human_only=False)
    keys, stop = read_edges(replay, row["MapMd5"])
    judge = np.frombuffer(gzip.decompress(base64.b64decode(row["JudgementBreakdown"])[4:]), np.uint8) - 48
    if int((judge == 5).sum()) != row["CountMiss"]:
        raise ValueError("Stored miss totals and breakdown disagree")
    # Judgements are in play order. Approximate their timestamps by sorted note/hold-end times.
    times = np.sort([t for t,_,_ in notes] + [e for t,_,e in notes if e>t])
    if len(judge) > len(times):
        raise ValueError("Score is longer than its source chart")
    played = times[:len(judge)]
    q, starts, local = rating_profile(notes)
    aligned = []
    for lane, presses in enumerate(keys):
        target = np.array([t for t,l,_ in notes if l==lane and t<=stop])
        if not len(target):
            continue
        for t in presses:
            i = np.searchsorted(target,t)
            err = int(t - min(target[max(i-1,0):i+1], key=lambda x: abs(t-x)))
            if abs(err) <= row["JudgementWindowMiss"]:
                aligned.append((t,err))
    windows = []
    for start in range(0, stop, 4000):
        end = min(start+4000, stop+1)
        selected = judge[(played>=start)&(played<end)]
        if len(selected)<8:
            continue
        errs = [abs(e) for t,e in aligned if start<=t<end]
        heads = [(t,l,e) for t,l,e in notes if start<=t<end]
        count = collections.Counter(t for t,l,e in heads)
        hands = collections.Counter(l//2 for t,l,e in heads)
        windows.append(dict(start_ms=start,end_ms=end,judged=len(selected),
                            misses=int((selected==5).sum()),bad_fraction=float((selected>=3).mean()),
                            local_q=float(np.interp((start+end)/2, starts+7500, local)),
                            nps=1000*len(heads)/(end-start),
                            chords=sum(v>1 for v in count.values())/max(len(count),1),
                            same_hand_share=max(hands.values(),default=0)/max(len(heads),1),
                            median_nearest_press_ms=float(np.median(errs)) if errs else None))
    return dict(title=doc["Title"],difficulty=doc["DifficultyName"], q=q, last_frame_ms=stop,
                accuracy=row["Accuracy"],misses=row["CountMiss"],judged=len(judge),
                chart_events=len(times),windows=windows)


def report(root):
    db = (root / "quaver.db").absolute()
    con = sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    data = []
    try:
        for row in con.execute("""
            SELECT s.Id, s.MapMd5, s.Accuracy, s.JudgementBreakdown, s.CountMiss, s.JudgementWindowMiss,
                   m.Directory, m.Path
            FROM Score s JOIN Map m ON m.Md5Checksum = s.MapMd5
            WHERE s.Mode=1 AND s.Mods=0 AND m.MineCount=0 ORDER BY s.Id"""):
            qua = root/"Songs"/row["Directory"]/row["Path"]
            replay = root/"Data/r"/f"{row['Id']}.qr"
            data.append(window_report(qua,replay,row))
    finally:
        con.close()
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("quaver", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    summaries = report(args.quaver)
    args.out.write_text(json.dumps(summaries,indent=2))
    for sample in summaries:
        worst = max(sample["windows"],key=lambda w:w["misses"])
        print(sample["title"],sample["judged"],sample["chart_events"],sample["misses"],worst)
