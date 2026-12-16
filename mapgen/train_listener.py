"""Pretrain the music encoder on human presses, holds, releases, chords and phrase density."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .analysis_v7 import PLAN, STYLE_SCALE
from .corpus_v7 import location
from .data_v7 import FeatureBank, audio_arrays, collate, loaded_records, to_device, tokens_by_tick
from .events_v7 import ACTIONS, CHORD, DOWN, UP
from .listener import Listener, SECTION_WIDTH, SUB
from .timing_v7 import TICKS


class Recordings(torch.utils.data.Dataset):
    def __init__(self, root, split):
        self.root = root
        self.records = loaded_records(root, split)
        self.bank = FeatureBank(root)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        r = self.records[index]
        audio = audio_arrays(self.root, self.bank, r["audio"])
        with np.load(location(self.root, "charts", r["id"], ".npz")) as f:
            grid, pulse, plan = f["grid"], f["pulse"], f["plan"]
            truth, _ = tokens_by_tick(f["seq"], len(grid))
        return dict(audio, grid=grid, pulse=pulse, plan=plan, truth=truth,
                    q=np.float32(r["target_q"]), style=np.asarray(r["style"], np.float32),
                    nbeat=np.int32(len(pulse)), nframe=np.int32(len(audio["fast"])))

    def batches(self, budget, seed):
        # Bucket by duration and tempo to bound both beat and frame padding.
        rng = np.random.default_rng(seed)
        cost = np.array([max(r["beats"], int(r["duration"] * 2)) for r in self.records])
        order = np.argsort(cost * rng.uniform(.92, 1.08, len(cost)))
        packs, pack, maximum = [], [], 0
        for i in order:
            c = cost[i]
            if pack and max(maximum, c) * (len(pack) + 1) > budget:
                packs.append(pack)
                pack, maximum = [], 0
            pack.append(i)
            maximum = max(maximum, c)
        if pack:
            packs.append(pack)
        rng.shuffle(packs)
        return packs


class Forecast(nn.Module):
    """The request is provided only to the prediction heads, never to the encoder."""

    def __init__(self, width):
        super().__init__()
        self.listener = Listener(width)
        self.request = nn.Sequential(nn.Linear(1 + len(STYLE_SCALE), 192), nn.SiLU(),
                                     nn.Linear(192, SECTION_WIDTH))
        self.mix = nn.Sequential(nn.Linear(SECTION_WIDTH * 2, SECTION_WIDTH), nn.SiLU())
        self.plan = nn.Linear(SECTION_WIDTH, len(PLAN))
        self.detail = nn.Linear(SECTION_WIDTH, width * SUB)
        self.grid = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.SiLU(),
                                  nn.Linear(width, TICKS // SUB * 4))
        labels = np.column_stack((CHORD > 0, (ACTIONS == DOWN).any(1), (ACTIONS == UP).any(1), CHORD > 1))
        self.register_buffer("labels", torch.tensor(labels, dtype=torch.float32))
        self.register_buffer("positive", torch.tensor([6., 18., 18., 11.]))
        self.register_buffer("scale", torch.tensor(STYLE_SCALE))

    def forward(self, b):
        local, context = self.listener(b)
        request = self.request(torch.cat((b["q"][:, None] / 20, b["style"] / self.scale), -1))
        mix = self.mix(torch.cat((context, request[:, None].expand_as(context)), -1))
        logits = self.grid(local + self.detail(mix).view_as(local)).reshape(len(mix), -1, 4).float()
        truth = self.labels[b["truth"].long()]
        valid = torch.arange(mix.shape[1], device=mix.device)[None] < b["nbeat"][:, None]
        target = valid.repeat_interleave(TICKS, 1)[..., None]
        loss = F.binary_cross_entropy_with_logits(logits, truth, pos_weight=self.positive, reduction="none")
        per_task = (loss * target).sum((0, 1)) / target.sum()
        plan = (F.softplus(self.plan(mix).float()) - b["plan"].float()).abs().mean(-1)
        plan = (plan * valid).sum() / valid.sum()
        return torch.cat((per_task, plan[None]))


def report(sums, count):
    mean = (sums / count).tolist()
    return dict(zip(("press", "hold", "release", "chord", "plan"), (round(v, 6) for v in mean)))


def train(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(3)
    torch.cuda.set_per_process_memory_fraction(args.vram_fraction)
    start = time.monotonic()
    args.out.mkdir(exist_ok=True, parents=True)
    data = Recordings(args.root, "train")
    val = Recordings(args.root, "val")
    batches = [data.batches(args.budget, args.seed + i) for i in range(args.epochs)]
    total = sum(map(len, batches))
    def loader(dataset, packs):
        return torch.utils.data.DataLoader(
            dataset, batch_sampler=packs, num_workers=args.workers, collate_fn=collate,
            pin_memory=True, multiprocessing_context="fork", prefetch_factor=2)

    model = Forecast(args.width).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, fused=True, betas=(.9, .975), weight_decay=.03)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, args.lr, total_steps=total, pct_start=.06, cycle_momentum=False)
    weights = torch.tensor([1., .7, .6, .65, .3], device="cuda")
    params = sum(p.numel() for p in model.listener.parameters())
    print(json.dumps(dict(gpu=torch.cuda.get_device_name(), params=params, train=len(data),
                          val=len(val), steps=total, epochs=args.epochs, batch_counts=list(map(len, batches)))),
          flush=True)
    seen, step, best = 0, 0, math.inf
    for epoch, packs in enumerate(batches, 1):
        model.train()
        train_sum = torch.zeros(5, device="cuda")
        count = 0
        for raw in loader(data, packs):
            b = to_device(raw)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", torch.bfloat16):
                metrics = model(b)
            loss = metrics @ weights
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            step += 1
            n = len(raw["q"])
            train_sum += metrics.detach() * n
            count += n
            seen += n
            if step in (1, 10) or step % 100 == 0:
                t = time.monotonic() - start
                print(json.dumps(dict(epoch=epoch, step=step, seen=seen, seconds=round(t, 2),
                                      charts_s=round(seen/t, 2), grad=round(float(norm), 3),
                                      peak_gb=round(torch.cuda.max_memory_reserved()/1e9, 2),
                                      **report(train_sum, count))), flush=True)
        model.eval()
        val_sum = torch.zeros(5, device="cuda")
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            for raw in loader(val, val.batches(args.budget, args.seed)):
                val_sum += model(to_device(raw)) * len(raw["q"])
        score = float(val_sum @ weights) / len(val)
        result = dict(epoch=epoch, step=step, score=score, val=report(val_sum, len(val)),
                      train=report(train_sum, count), elapsed=round(time.monotonic()-start, 2))
        print(json.dumps(result), flush=True)
        ckpt = dict(width=args.width, listener=model.listener.state_dict(), result=result)
        torch.save(ckpt, args.out / f"epoch{epoch}.pt")
        if score < best:
            best = score
            torch.save(ckpt, args.out / "best.tmp")
            (args.out / "best.tmp").replace(args.out / "best.pt")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--width", type=int, default=192)
    parser.add_argument("--budget", type=int, default=6400, help="Padded beats per optimizer step")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--lr", type=float, default=.00075)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--vram-fraction", type=float, default=.70)
    parser.add_argument("--seed", type=int, default=7117)
    train(parser.parse_args())


if __name__ == "__main__":
    main()
