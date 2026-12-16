"""Fixed unseen recording evaluation. Reference charts are opened only after generation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from .corpus_v7 import location
from .data_v7 import audio_arrays, collate, generation_input, to_device
from .metrics_v7 import audio_evidence, gameplay_score, measure, reference_metrics
from .policy_v7 import Sampling
from .sample_v7 import Sampler, RolloutLimit, events_from_rollout
from .storage_v7 import FeatureBank
from .timing_v7 import clock_grid, infer_timing, timing_errors


def chord_cap(q):
    return 2 if q <= 14.5 else 3 if q <= 23 else 4


@torch.no_grad()
def raw_grid(model, audio):
    dev = model.gap.weight.device
    x = to_device(collate([dict(fast=audio["fast"], flux=audio["flux"],
                                 nframe=np.int32(len(audio["fast"])))]), dev)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
        prob = model.clock.activations(x["fast"], x["flux"], x["nframe"])[0].cpu().numpy()
    return infer_timing(audio["flux"].reshape(-1), prob, audio["beat_prior"])


@torch.no_grad()
def blind_one(model, audio, q, sampler, seed):
    timing, timing_meta = raw_grid(model, audio)
    b = to_device(collate([generation_input(audio, timing, q, cap=chord_cap(q))]), model.gap.weight.device)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=model.gap.weight.is_cuda):
        hidden = model.encode(b)
        mem = model.condition(b, hidden)
    result = sampler.sample(b, mem, seed)
    notes = [x.notes() for x in events_from_rollout(result)]
    return notes, timing, timing_meta


def aggregate(rows):
    ok = [r for r in rows if r["success"]]
    result = dict(total=len(rows), failed=len(rows)-len(ok), score=float(np.mean([r["score"] for r in rows])))
    if ok:
        # A global average can hide a model that overshoots easy requests while
        # turning every high-difficulty chart down. Penalize bias by request band.
        q = np.array([r["requested"] for r in ok])
        error = np.array([r["rating"] for r in ok]) - q
        bands = (q < 9, (q >= 9) & (q <= 16), q > 16)
        result["rating_bias"] = float(error.mean())
        result["mean_band_bias"] = float(sum(abs(error[b].sum()) for b in bands) / len(ok))
        result["score"] -= .20 * result["mean_band_bias"]
        for key in ("onset_f1", "release_f1", "start_f1", "lane_f1", "rating_error", "peak_above_q",
                    "p90_above_q", "coverage", "hole_seconds", "illegal", "close_rows",
                    "phase_ms", "drift_ms_120s", "within_20ms", "diversity"):
            values = np.array([r[key] for r in ok])
            result[key] = float(np.mean(values))
            if key in ("phase_ms", "drift_ms_120s", "peak_above_q"):
                result["median_"+key] = float(np.median(values))
                result["p90_"+key] = float(np.percentile(values,90))
    return result


@torch.no_grad()
def blind_benchmark(model, root, selection, seed=7117, *, group=1, split="val", sampler=None):
    records = {r["id"]:r for r in json.loads((root / "compiled.json").read_text())["records"]}
    chosen = [records[key] for key in json.loads(Path(selection).read_text())]
    if not chosen or any(r["split"] != split for r in chosen) or len({r["group"] for r in chosen}) != len(chosen):
        raise ValueError(f"Evaluation requires one chart per distinct {split} recording group")
    bank = FeatureBank(root)
    rows = []
    model.eval()
    if sampler is None:
        sampler = Sampler(model, group, 4096, max_events=16384, params=Sampling())
    for ix, r in enumerate(chosen):
        aid, q = r["audio"], r["q"]
        audio = audio_arrays(root, bank, aid)
        audio["beat_prior"] = np.load(location(root, "beats", aid, ".npy"))
        evidence = audio_evidence(audio)
        row = dict(id=r["id"], title=r["title"], audio=aid, requested=q, source=r["source"], seed=seed+ix)
        try:
            candidates, estimated, info = blind_one(model, audio, q, sampler, seed+ix)
        except RolloutLimit as e:
            rows.append(dict(row, success=False, reason=str(e), score=-20.))
            continue
        clock, _ = clock_grid(estimated, (len(audio["fast"])-1)*10)
        scores = [measure(notes, evidence, clock) for notes in candidates]
        values = [gameplay_score(m, q) for m in scores]
        pick = int(np.argmax(values))
        notes, measured = candidates[pick], scores[pick]
        if len(notes) < 8:
            rows.append(dict(row, success=False, reason="empty chart", score=-20.))
            continue
        # The selection above sees no human timing, style, note count or target events.
        with np.load(location(root, "notes", r["id"], ".npz")) as f:
            reference, grid = f["notes"], f["timing"]
        matches = reference_metrics(notes, reference)
        errors = timing_errors(estimated, grid, evidence["duration"]*1000)
        diversity = float(np.mean([1-reference_metrics(n, notes)["lane_f1"] for j,n in enumerate(candidates)
                                   if j != pick])) if len(candidates) > 1 else 0.
        score = (values[pick] + 3*matches["onset_f1"] + .7*matches["release_f1"]
                 + .6*matches["start_f1"] + .5*errors["within_20ms"])
        rows.append(dict(row, **measured, **matches, **errors, success=True, score=float(score),
                         timing=info, rating_error=abs(measured["rating"]-q),
                         peak_above_q=measured["peak"]-q, p90_above_q=measured["p90"]-q,
                         diversity=diversity, chosen=pick))
    return aggregate(rows), rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("selection", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--split", choices=("val", "test"), required=True)
    parser.add_argument("--seed", type=int, default=7117)
    parser.add_argument("--group", type=int, default=1)
    args = parser.parse_args()
    from .train_v7 import load_policy
    t = time.monotonic()
    model = load_policy(args.checkpoint).freeze_for_inference()
    stats, rows = blind_benchmark(model, args.root, args.selection, args.seed, group=args.group, split=args.split)
    focused = [r for r in rows if 9 <= r["requested"] <= 16]
    result = dict(overall=stats, q9_16=aggregate(focused) if focused else None,
                  seconds=time.monotonic()-t, rows=rows)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(result, indent=2))
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()
