"""Beat-local supervised gameplay critic. Corruptions compare the same music and difficulty."""
from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .corpus_v7 import location
from .data_v7 import audio_arrays, collate, epoch_batches, loaded_records, to_device, tokens_by_tick
from .storage_v7 import FeatureBank
from .events_v7 import ACTIONS, DOWN, TAP, UP
from .policy_v7 import gather_rows
from .timing_v7 import TICKS
from .train_v7 import atomic_save, emit

DEFECTS = ("accent", "timing", "release", "repetition", "spike", "imbalance", "chord", "hole")
AUDIO_DIM = 18


class CriticCharts(torch.utils.data.Dataset):
    """Only materialize inputs used by the local critic and its corruption process."""
    def __init__(self, root, records):
        self.root, self.records = Path(root), records
        self.bank = FeatureBank(self.root)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        chart = self.records[i]
        audio = audio_arrays(self.root, self.bank, chart["audio"])
        with np.load(location(self.root, "charts", chart["id"], ".npz")) as f:
            grid, pulse = f["grid"], f["pulse"]
            first, end = f["bounds"]
            truth, _ = tokens_by_tick(f["seq"], len(grid))
        return dict(fast=audio["fast"], flux=audio["flux"], piano=audio["piano"],
                    nframe=np.int32(len(audio["fast"])), q=np.float32(chart["target_q"]),
                    grid=grid, pulse=pulse, truth=truth.reshape(-1, TICKS),
                    first=first, end=end, nbeat=np.int32(len(pulse)))


def audio_context_base(b):
    frame = torch.minimum((b["grid"]/10).round().long().clamp_min(0), b["nframe"][:, None]-1)
    dyn = b["fast"][..., 64:].float().unflatten(-1, (4, 4))
    attack = b["flux"].float().amax(-1, keepdim=True).clamp_max(25)/6
    mix = b["fast"][..., :64].float().mean(-1, keepdim=True)/24
    fast = torch.cat((dyn[..., :2].flatten(-2) / 24, mix, attack), -1)
    piano = b["piano"].float() / 255
    sustain = piano[..., :88]
    release = F.pad((sustain[:, :-1] - sustain[:, 1:]).relu().amax(-1), (0, 1))
    music = torch.stack((sustain.amax(-1), piano[..., 88:].amax(-1), release), -1)
    index = torch.arange(frame.shape[1], device=frame.device)
    phase = torch.stack((index % 48 == 0, index % 12 == 0, index % 8 == 0), dim=-1).float()
    pulse = b["pulse"][..., 2:3].repeat_interleave(TICKS, 1)
    return torch.cat((gather_rows(fast, frame), gather_rows(music, frame//4),
                      phase[None].expand(len(frame), -1, -1), pulse), -1)


def audio_context_for_q(base_context, q):
    out = base_context.new_empty((*base_context.shape[:2], AUDIO_DIM))
    out[..., :-1].copy_(base_context)
    out[..., -1].fill_(float(q) / 20.0)
    return out


def audio_context(b):
    base = audio_context_base(b)
    q = (b["q"] / 20)[:, None, None].expand(len(base), base.shape[1], 1)
    return torch.cat((base, q), -1)


class Residual(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.conv = nn.Conv1d(width, width*2, 5, padding=2*dilation, dilation=dilation)
        self.drop = nn.Dropout(.08)

    def forward(self, x, mask):
        y = self.norm(x)*mask
        return x + self.drop(F.glu(self.conv(y.transpose(1,2)).transpose(1,2), dim=-1))


class Critic(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("actions", torch.tensor(ACTIONS, dtype=torch.long), persistent=False)
        self.register_buffer("digits", torch.tensor([1, 4, 16, 64]), persistent=False)
        self.subdivision = nn.Sequential(nn.Conv1d(AUDIO_DIM + 16, 64, 9, stride=4, padding=4),
                                         nn.SiLU(), nn.Conv1d(64, 80, 5, padding=2), nn.SiLU())
        self.beat = nn.Linear(12*80, 192)
        self.blocks = nn.ModuleList(Residual(192, d) for d in (1, 2, 4, 8, 16, 1))
        self.output = nn.Sequential(nn.LayerNorm(192), nn.Linear(192, len(DEFECTS)))

    def forward(self, context, tokens, nbeat):
        a = self.actions[tokens.flatten(1).long()]
        down, up = a == DOWN, a == UP
        held = torch.cumsum(down.int() - up.int(), dim=1).clamp(0, 1)
        states = torch.cat((a == TAP, down, up, held), -1).to(context.dtype)
        if len(context) == 1:
            context = context.expand(len(a), -1, -1)
        x = self.subdivision(torch.cat((context, states), -1).transpose(1, 2))
        h = self.beat(x.transpose(1, 2).reshape(len(a), -1, 12*80))
        valid = torch.arange(h.shape[1], device=h.device)[None] < nbeat[:, None]
        for block in self.blocks:
            h = block(h, valid.unsqueeze(-1))
        return self.output(h).float()

    @torch.no_grad()
    def corrupt(self, b, context, kinds):
        tokens = b["truth"].flatten(1).long()
        batch, size = tokens.shape
        device = tokens.device
        time = torch.arange(size, device=device)[None]
        actions = self.actions[tokens]
        tap, up = actions == TAP, actions == UP
        occupied = (actions == DOWN).int().sub(up.int()).cumsum(1) > 0
        # Bias the windows towards real notes. An empty intro cannot teach missing accents.
        weight = (tap.any(-1).float() + up.any(-1).float() * .25
                  + .0001 * (time < b["end"][:, None]))
        centre = torch.multinomial(weight, 1)
        radius = torch.randint(3, 15, (batch, 1), device=device)
        region = ((time // TICKS - centre // TICKS).abs() <= radius) & (time < b["end"][:,None])
        region = region & (time >= b["first"][:, None])
        severity = .45 + .55 * torch.rand(batch, 1, 1, device=device)
        selected = (torch.rand(batch, size, 1, device=device) < severity)
        blank = torch.where(tap, 0, actions)
        available = (blank == 0) & ~occupied
        shift = torch.randint(4, 11, (batch, 1), device=device)
        right = (time - shift).clamp_min(0)
        delayed = gather_rows(tap, right)
        accent = (context[..., 9] > .62) | (time % TICKS == 0)
        beat0 = (centre // TICKS) * TICKS
        loop = gather_rows(tap, (time % TICKS) + beat0)
        side = torch.randint(0, 2, (batch, 1, 1), device=device)
        hand = (torch.arange(4, device=device)//2 == side)
        lanes = torch.randint(0, 4, (batch, size), device=device)
        choose = F.one_hot(lanes, 4).bool()
        spike = choose & ((time % 6) == 0).unsqueeze(-1)
        chord = tap.any(-1, keepdim=True) & (choose | choose.roll(1, -1))
        variants = (tap & ~accent.unsqueeze(-1), delayed, tap, loop, tap | spike,
                    (tap.any(-1, keepdim=True) & hand & (choose | choose.roll(2, -1))),
                    tap | chord, torch.zeros_like(tap))
        altered = tap
        for k, variant in enumerate(variants):
            altered = torch.where((kinds == k)[:, None, None], variant, altered)
        changed = torch.where(available & altered, TAP, blank)
        changed = torch.where(region.unsqueeze(-1) & selected, changed, actions)
        # Release corruption exclusively moves end events into 1-tick gaps before later presses.
        future = torch.where((actions == TAP) | (actions == DOWN), time[..., None], size)
        next_press = future.flip(1).cummin(1).values.flip(1)
        target = (next_press - 1).clamp(0, size-1)
        release_mask = (up & region.unsqueeze(-1) & (kinds == 2)[:,None,None] &
                        (next_press < size) & (target > time[...,None]) & selected)
        inserted = torch.zeros_like(actions).scatter_reduce_(1, target, release_mask.long(), "amax")
        changed = torch.where(release_mask, 0, changed)
        changed = torch.where(inserted != 0, UP, changed)
        diff = (changed != actions).any(-1).reshape(batch,-1,TICKS).sum(-1).float()
        amount = F.avg_pool1d(diff[:, None], 5, stride=1, padding=2)[:,0]
        scale = torch.where((kinds == 2)[:,None], .17, 1.15)
        labels = (amount / scale).clamp(0, 1).unsqueeze(-1) * F.one_hot(kinds, len(DEFECTS))[:, None]
        return (changed * self.digits).sum(-1), labels


def critic_loss(model, b, kinds):
    context = audio_context(b)
    changed, labels = model.corrupt(b, context, kinds)
    tokens = torch.cat((b["truth"].flatten(1), changed), 0)
    pred = model(context.repeat(2, 1, 1), tokens, b["nbeat"].repeat(2))
    clean, bad = pred.chunk(2)
    valid = (torch.arange(clean.shape[1], device=clean.device)[None] < b["nbeat"][:,None]).unsqueeze(-1)
    target = torch.cat((torch.zeros_like(labels), labels))
    bce = F.binary_cross_entropy_with_logits(pred, target, reduction="none", pos_weight=pred.new_tensor(60.))
    region = (labels > .1) & valid
    delta = bad - clean
    pair = F.softplus(1. - delta)
    loss = (bce*valid.repeat(2,1,1)).sum() / (2 * valid.sum() * len(DEFECTS))
    loss = loss + .28 * (pair*region).sum()/region.sum().clamp_min(1)
    return loss, ((delta > 0) & region).sum((0,1)), region.sum((0,1))


def load_critic(path, device):
    model = Critic()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["model"])
    return model.eval().to(device)


def train(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    if args.vram_fraction:
        torch.cuda.set_per_process_memory_fraction(args.vram_fraction)
    train = loaded_records(args.root, "train")
    val = loaded_records(args.root, "val")[:args.val_limit]
    print("training", len(train), "validation", len(val), flush=True)
    model = Critic().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=.0003, fused=True)
    args.out.mkdir(exist_ok=True, parents=True)
    start = time.monotonic()
    best = -1.
    step = 0
    for epoch in range(args.epochs):
        for split, recs in [("train", train), ("val", val)]:
            fitting = split=="train"
            model.train(fitting)
            ds = CriticCharts(args.root, recs)
            batches = epoch_batches(recs, args.budget, args.seed + epoch * fitting, balance=fitting)
            it = torch.utils.data.DataLoader(ds, batch_sampler=batches, collate_fn=collate,
                                             num_workers=args.workers, pin_memory=True)
            correct = torch.zeros(len(DEFECTS), device="cuda")
            count = torch.zeros_like(correct)
            total = torch.zeros((), device="cuda")
            fork = torch.random.fork_rng(devices=[0], enabled=not fitting)
            with fork, torch.set_grad_enabled(fitting):
                if not fitting:
                    torch.manual_seed(args.seed + 53)
                for j, b in enumerate(it):
                    batch = to_device(b)
                    kinds = torch.randint(0, len(DEFECTS), (len(b["q"]),), device="cuda")
                    if fitting:
                        opt.zero_grad(set_to_none=True)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        loss, hit, n = critic_loss(model, batch, kinds)
                    if fitting:
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                        opt.step()
                        step += 1
                    total += loss.detach()
                    correct += hit
                    count += n
                    if fitting and (j==0 or (j+1)%100==0):
                        print(step, float(total)/(j+1), round(time.monotonic()-start,1), flush=True)
                    if fitting and args.steps and j+1 >= args.steps:
                        break
                accuracies = correct/count.clamp_min(1)
                score = float(accuracies.mean())
                emit(args.out, epoch=epoch+1, step=step, split=split, loss=float(total)/(j+1),
                     pair_accuracy=score, by_defect=dict(zip(DEFECTS, accuracies.tolist())), support=count.tolist())
                if not fitting and score > best:
                    best = score
                    atomic_save(dict(model=model.state_dict(), epoch=epoch+1, score=score), args.out/"best.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--seed", type=int, default=723)
    parser.add_argument("--val-limit", type=int, default=512)
    parser.add_argument("--budget", type=int, default=24000)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--vram-fraction", type=float)
    train(parser.parse_args())
