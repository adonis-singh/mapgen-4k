"""Fit a regularised pairwise ranking model from explicitly supplied playtest votes."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import zipfile

import numpy as np
from .analysis_v7 import STYLE, analyse_chart
from .events_v7 import encode
from .timing_v7 import clock_grid, TICKS
from .metrics_v7 import audio_evidence, measure
from .signal_ops import expit

FEATURES = ("accuracy", "peak", "p90", "holes", "clean_releases", "spacing", "balance",
            "jacks", "attack", "releases", "sustains", "triples", "burst")


def preference_vector(m, q):
    return np.array([-abs(m["rating"]-q)/4, -(m["peak"]-q)/6, -(m["p90"]-q)/4,
                     -m["hole_seconds"]/10, -max(0., 85-m["min_gap"])/85 if m["min_gap"] >= 0 else 0,
                     -m["close_rows"]/10, -m["imbalance"]*4, -m["jacks"]*3, m["attack"],
                     m["release"], m["sustain"], -m["triples"]/10, -m["burst"]/12], np.float64).clip(-2,2)


def fit(votes, regularization=2.5):
    from scipy.optimize import minimize
    differences = np.array([np.subtract(v["preferred"], v["rejected"]) for v in votes])
    def objective(w):
        logits = differences @ w
        return (np.logaddexp(0., -logits).sum() + .5 * regularization * (w@w),
                -expit(-logits) @ differences + regularization*w)
    result = minimize(objective, np.zeros(len(FEATURES)), jac=True, method="BFGS")
    if not result.success:
        raise RuntimeError(result.message)
    return dict(features=FEATURES, weights=result.x.tolist(), ballots=len(votes),
                references=[(v["difficulties"], v["styles"]) for v in votes])


def preferred_controls(profile, q, predicted):
    """Use each preferred pack as one style reference; keep duration and strain tied to this song."""
    styles = []
    for difficulty, values in profile["references"]:
        w = np.exp(-np.abs(np.asarray(difficulty)-q)/1.5)
        styles.append(np.average(np.asarray(values), weights=w, axis=0))
    centre = .75 * np.mean(styles, axis=0) + .25 * np.asarray(predicted)
    keys = ("holds","chords","tech","jacks","consistency","jumpstream","rolls")
    return {name:float(centre[STYLE.index(name)]) for name in keys}


def preference_score(model, metrics, q):
    return float(preference_vector(metrics, q) @ model["weights"])


def read_maps(path):
    from .prepare_v2 import parse_qua
    with zipfile.ZipFile(path) as z:
        maps = {}
        audio_files = set()
        for name in z.namelist():
            if name.endswith(".qua"):
                d, notes, timing = parse_qua(z.read(name).decode("utf-8-sig"), human_only=False)
                q = float(re.search(r"\(([0-9.]+)\)$", d["DifficultyName"]).group(1))
                maps[q] = sorted(notes), timing
                audio_files.add(d["AudioFile"])
        filename, = audio_files
        audio = z.read(filename)
    return audio, maps


def ballot(weights, preferred, rejected, *, difficulty=None, start_ms=0, end_ms=None):
    import torch

    from .audio_v5 import mix_log_mel
    from .decode_v7 import decode
    from .transcribe_v7 import extract_acoustics

    track, first = read_maps(preferred)
    other, second = read_maps(rejected)
    if track != other:
        raise ValueError("A/B comparison requires identical audio")
    difficulties = sorted(first.keys() & second.keys()) if difficulty is None else [difficulty]
    if not difficulties:
        raise ValueError("No matching difficulties")
    aid = hashlib.sha256(track).hexdigest()[:24]
    mono = decode(track).mean(0)
    audio = extract_acoustics(mono, 44100, weights)
    mix = mix_log_mel(torch.from_numpy(mono))
    audio["fast"] = (mix * 24).round().clamp(-127, 127).to(torch.int8).numpy()
    end_ms = end_ms if end_ms is not None else len(audio["fast"])*10
    if not 0 <= start_ms < end_ms <= len(audio["fast"])*10:
        raise ValueError("Select an interval inside the recording")
    evidence = audio_evidence({k: audio[k][start_ms//dt:(end_ms+dt-1)//dt]
                               for k,dt in (("fast",10), ("flux",5), ("piano",40))})
    # Identify the comparison by audio and actual chart contents. Re-exporting the
    # same notes under a different filename must not multiply a player's vote.
    variants = sorted(json.dumps([maps[q][0] for q in difficulties]) for maps in (first, second))
    pair = hashlib.sha256(json.dumps([aid, difficulties, start_ms, end_ms, variants]).encode()).hexdigest()
    report = dict(pair=pair, audio=aid, winner=preferred.name, loser=rejected.name,
                  difficulties=difficulties, start_ms=start_ms, end_ms=end_ms, styles=[])
    for name, maps in (("preferred", first), ("rejected", second)):
        vectors = []
        for q in difficulties:
            original, timing = maps[q]
            notes = [(t-start_ms,l,min(e,end_ms)-start_ms if e>t else -1)
                     for t,l,e in original if start_ms <= t < end_ms]
            timing = timing.copy()
            timing[:,0] -= start_ms
            grid,_ = clock_grid(timing,end_ms-start_ms)
            if name == "preferred":
                events = encode(notes,grid,end_ms-start_ms)
                style,_ = analyse_chart(events,grid[TICKS//2::TICKS])
                report["styles"].append(style.tolist())
            m = measure(notes, evidence, grid)
            vectors.append(preference_vector(m, q))
        # One vote about a pack has unit weight even when it contains multiple difficulties.
        report[name] = np.mean(vectors, axis=0).tolist()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("ballots", type=Path)
    parser.add_argument("preferred", type=Path)
    parser.add_argument("rejected", type=Path)
    parser.add_argument("--difficulty", type=float)
    parser.add_argument("--start-ms", type=int, default=0)
    parser.add_argument("--end-ms", type=int)
    args = parser.parse_args()
    vote = ballot(args.weights, args.preferred, args.rejected, difficulty=args.difficulty,
                  start_ms=args.start_ms, end_ms=args.end_ms)
    votes = json.loads(args.ballots.read_text()) if args.ballots.exists() else []
    votes = [v for v in votes if v["pair"] != vote["pair"]] + [vote]
    profile = fit(votes)
    tmp = args.ballots.with_suffix(".writing")
    tmp.write_text(json.dumps(votes, indent=2))
    tmp.replace(args.ballots)
    print(json.dumps(profile, indent=2))


if __name__ == "__main__":
    main()
