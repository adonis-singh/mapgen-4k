"""Full-song, paired-difficulty training batches. Masked regions share the causal target format."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from .analysis_v7 import (MIRROR_PLAN, STYLE_SCALE, analyse_music, motif_targets, pattern_weights)
from .corpus_v7 import location
from .events_v7 import BOS, CHORD, MAX_EVENTS, MIRROR, STOP, history, limits
from .storage_v7 import FeatureBank
from .metrics_v7 import coverage_deadlines
from .timing_v7 import TICKS, clock_grid, timing_labels

MASK = 256


def loaded_records(root, split, audio=True):
    bank = FeatureBank(root)
    rows = json.loads((root / "compiled.json").read_text())["records"]
    return [c for c in rows if c["split"] == split and
            (not audio or (c["audio"] in bank.rows and location(root, "pitch", c["audio"], ".npz").exists()))]


def epoch_batches(records, budget, seed, balance=True):
    """Shuffle within length bands. Pack two difficulties of the same recording together when possible."""
    rng = np.random.default_rng(seed)
    ids = list(range(len(records)))
    if balance:
        weight = pattern_weights(records)
        ids.extend(rng.choice(len(records), len(records)//4, p=weight/weight.sum()).tolist())
    groups = defaultdict(list)
    for i in ids:
        groups[records[i]["audio"]].append(i)
    packs = []
    for group in groups.values():
        rng.shuffle(group)
        for pos in range(0, len(group), 2):
            pair = group[pos:pos+2]
            size = max(records[i]["duration"] for i in pair)
            steps = max(records[i]["events"] for i in pair)
            beats = max(records[i]["beats"] for i in pair)
            cost = min(MAX_EVENTS, steps) + min(4096, beats)*2 + int(min(720, size)*2)
            band = (round(3 * np.log2(max(1, size))), round(2 * np.log2(max(1, steps))))
            packs.append((band, rng.random(), pair, cost))
    result, batch, worst = [], [], 0
    for _, _, pair, cost in sorted(packs):
        if batch and max(cost, worst) * (len(batch)+len(pair)) > budget:
            result.append(batch)
            batch, worst = [], 0
        if cost * len(pair) > budget:
            result.extend([[i] for i in pair])
        else:
            batch.extend(pair)
            worst = max(worst, cost)
    if batch:
        result.append(batch)
    rng.shuffle(result)
    return result


def audio_arrays(cache, bank, aid):
    fast, mid = bank[aid]
    with np.load(location(cache, "pitch", aid, ".npz")) as f:
        return aligned_audio(fast, mid, f["piano"], f["flux"])


def aligned_audio(fast, mid, piano, flux):
    """Align the pitch and onset tracks to the two feature clocks, including the last partial frame."""
    n = len(fast)
    return dict(fast=fast, mid=mid,
                piano=piano[np.minimum(np.arange(len(mid)), len(piano)-1)],
                flux=flux[np.minimum(np.arange(n*2), len(flux)-1)].reshape(n, 2))


def audio_grid(audio, grid):
    return analyse_music(grid, audio["fast"], audio["mid"], audio["piano"])


def generation_input(audio, timing, q, *, known=None, style=None, cap=2, boundaries=None):
    """Only audio-derived timing, a user request, and optional *existing* content for an edit."""
    duration = (len(audio["fast"]) - 1) * 10
    grid, pulse = clock_grid(timing, duration)
    structure, recall = audio_grid(audio, grid)
    first, end = limits(grid, duration)
    if boundaries is not None:
        first, end = boundaries
    visible = np.full((len(pulse), TICKS), MASK, np.int16) if known is None else known
    return dict(audio, grid=grid, deadline=coverage_deadlines(grid, audio), pulse=pulse, structure=structure, recall=recall, known=visible,
                q=np.float32(q), cap=np.int32(cap), first=np.int32(first), end=np.int32(end),
                style=np.full(len(STYLE_SCALE), np.nan, np.float32) if style is None else style,
                nbeat=np.int32(len(pulse)), nframe=np.int32(len(audio["fast"])))


def tokens_by_tick(seq, n_ticks):
    """Keep the full chart grid even when the decoder trains on an event window."""
    events = seq[seq[:, 2] > 0]
    truth = np.zeros(n_ticks, np.int16)
    truth[events[:, 0]] = events[:, 2]
    return truth, events


def make_sample(record, root, bank, rng, audio=True, augment=True, max_events=MAX_EVENTS):
    with np.load(location(root, "charts", record["id"], ".npz")) as f:
        seq = f["seq"]
        grid, pulse, plan = f["grid"], f["pulse"], f["plan"]
        timing, (first, end) = f["timing"], f["bounds"]
    if audio:
        a = audio_arrays(root, bank, record["audio"])
    if augment and rng.random() < .5:
        seq[:, 2] = MIRROR[seq[:, 2]]
        plan = plan[:, MIRROR_PLAN]
    truth, events = tokens_by_tick(seq, len(grid))
    pos, time = events[:, 0], events[:, 3]
    true_clock = np.rint(grid).astype(np.float32)
    true_clock[pos] = time
    offset = np.zeros(len(grid), np.float32)
    offset[pos] = ((time-grid[pos]) / np.maximum(1, np.gradient(grid)[pos])).clip(-.5, .5)
    prev, down, ready, last = history(seq, first)
    start = int(rng.integers(0, max(1, len(seq) - max_events + 1)))
    sl = slice(start, start + max_events)
    seq, prev = seq[sl].copy(), prev[sl].copy()
    if len(pulse) > 4096:
        if audio:
            raise ValueError(f"Audio recording exceeds 4096 beats: {record['id']}")
        # Long chart-only marathons retain the actual hand state at each sampled boundary.
        begin = max(0, int(prev[0, 0]) // TICKS - 1)
        stop = min(len(pulse), begin + 4096)
        take = int(np.searchsorted(seq[:, 0], stop*TICKS))
        sl = slice(start, start+take)
        seq, prev = seq[:take], prev[:take]
        seq[:, 0] -= begin*TICKS
        prev[:, 0] -= begin*TICKS
        cut = slice(begin*TICKS, stop*TICKS)
        grid, truth, true_clock, offset = grid[cut], truth[cut], true_clock[cut], offset[cut]
        pulse, plan = pulse[begin:stop], plan[begin:stop]
        first, end = max(0, first - begin*TICKS), min(len(grid), end-begin*TICKS)
    length = len(pulse)
    truth = truth.reshape(length, TICKS)
    mask = np.ones(length, bool)
    if augment and rng.random() < .28 and length > 24:
        # Pick an occupied beat so very sparse charts retain at least one decoder target.
        occupied = seq[seq[:, 2] != 0, 0]
        if len(occupied):
            mid = int(rng.choice(occupied)) // TICKS
            span = min(int(rng.integers(4, 9))*4, length-1)
            lo = max(0, min(mid - span//2, length - span))
            mask[:] = False
            mask[lo:lo+span] = True
    known = np.where(mask[:, None], MASK, truth).astype(np.int16)
    supervised = mask[np.clip(seq[:, 0] // TICKS, 0, length-1)]
    if not mask.all():
        supervised &= seq[:, 1] != STOP
    if audio:
        structure, recall = audio_grid(a, grid)
        raw = dict(a, clock_target=timing_labels(len(a["fast"]), timing).astype(np.float16),
                   nframe=np.int32(len(a["fast"])))
    else:
        raw = {}
        structure = np.zeros((length, 7), np.float32)
        recall = np.full(length, -1, np.int32)
    style = np.array(record["style"], np.float32)
    # Condition on the chart's actual maximum attack chord, independent of its hold frequency.
    return dict(raw, grid=grid, pulse=pulse, plan=plan, truth=truth, known=known, mask=mask,
                offset=offset, true_clock=true_clock, seq=seq, prev=prev, down=down[sl], ready=ready[sl],
                last=last[sl], target=supervised, q=np.float32(record["target_q"]), style=style,
                cap=np.int32(CHORD[truth].max()), structure=structure, recall=recall,
                motif=motif_targets(truth, recall), first=np.int32(first), end=np.int32(end),
                nbeat=np.int32(length), nevent=np.int32(len(seq)))


class Charts(torch.utils.data.Dataset):
    def __init__(self, root, records, *, audio, augment, max_events=MAX_EVENTS, seed=7):
        self.root, self.records = Path(root), records
        self.bank = FeatureBank(self.root)
        self.audio, self.augment = audio, augment
        self.max_events, self.seed = max_events, seed
        self.rng = None

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        if self.rng is None:
            worker = torch.utils.data.get_worker_info()
            self.rng = np.random.default_rng(self.seed if worker is None else worker.seed)
        return make_sample(self.records[i], self.root, self.bank, self.rng, self.audio, self.augment,
                           self.max_events)


def collate(batch):
    result = {}
    for k in batch[0]:
        example = batch[0][k]
        if example.ndim == 0:
            result[k] = torch.from_numpy(np.array([b[k] for b in batch]))
            continue
        length = max(len(b[k]) for b in batch)
        out = np.zeros((len(batch), length, *example.shape[1:]), dtype=example.dtype)
        if k in ("recall", "motif"):
            out.fill(-1)
        for i, sample in enumerate(batch):
            n = len(sample[k])
            out[i, :n] = sample[k]
            if k in ("grid", "true_clock"):
                out[i, n:] = sample[k][-1]
            if k == "seq":
                out[i, n:, 1] = STOP
            if k == "prev":
                out[i, n:, 1] = BOS
        result[k] = torch.from_numpy(out)
    return result


def to_device(batch, device="cuda"):
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}
