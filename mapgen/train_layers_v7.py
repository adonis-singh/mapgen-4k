"""Learn the probability of a press, hold, release and jump at each sixteenth note."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .layers_v7 import CHANNELS, CONTEXT, TARGETS


class TemporalBlock(nn.Module):
    def __init__(self, width, dilation, dropout=0.10):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.conv = nn.Conv1d(width, width * 2, 3, padding=dilation, dilation=dilation)
        self.mix = nn.Linear(width, width)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask):
        h = self.norm(x) * mask
        h = self.conv(h.transpose(1, 2)).transpose(1, 2)
        return x + self.dropout(self.mix(F.glu(h, dim=-1)))


class LayerPlanner(nn.Module):
    def __init__(self, width=128):
        super().__init__()
        self.project = nn.Linear(CHANNELS, width)
        self.request = nn.Linear(CONTEXT, width)
        self.blocks = nn.ModuleList(TemporalBlock(width, d) for d in (1, 2, 4, 8, 16, 32, 2, 1))
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, TARGETS))

    def forward(self, audio, context, valid):
        inputs = audio.float() / 24
        if self.training:
            # Drop the entire mix, or individual instruments, per excerpt. A loud kick
            # alone should not be the only useful cue for the rest of the model.
            keep = torch.rand(len(inputs), 1, 5, device=audio.device)
            stem_mask = (keep[:, :, :4] > 0.07).repeat_interleave(8, dim=-1)
            mix_mask = keep[:, :, 4:] > 0.20
            inputs[:, :, :32] *= stem_mask
            inputs[:, :, 32:56] *= mix_mask
            inputs[:, :, 68:72] *= mix_mask
        x = self.project(inputs) + self.request(context)[:, None]
        mask = valid[:, :, None].to(x.dtype)
        for block in self.blocks:
            x = block(x, mask)
        return self.output(x).float()


class Windows:
    """Resident int8 features. Chunks never straddle recordings."""

    def __init__(self, root, split, device, width=256, channels=CHANNELS, targets=TARGETS, scale=1):
        self.channels, self.scale = channels, scale
        data = np.memmap(root / (split + ".bin"), dtype=np.int8, mode="c").reshape(-1, channels + targets)
        self.frames = torch.from_numpy(data).to(device)
        index = np.load(root / (split + ".npy"))
        count = np.ceil(index[:, 1] / width).astype(int)
        self.indices = torch.from_numpy(np.repeat(index[:, :2].astype(np.int64), count, 0)).to(device)
        self.context = torch.from_numpy(np.repeat(index[:, 2:].astype(np.float32), count, 0)).to(device)
        offsets = np.arange(count.sum()) - np.repeat(count.cumsum() - count, count)
        self.offset = torch.from_numpy(offsets * width).to(device)
        self.step = torch.arange(width, device=device)

    def crop(self, offset, length):
        # A different crop every pass avoids fixed boundaries in long patterns.
        return (torch.rand_like(length.float()) * (length - len(self.step) + 1).clamp_min(1)).long()

    def batches(self, batch, training):
        device = self.frames.device
        n = len(self.indices)
        order = torch.randperm(n, device=device) if training else torch.arange(n, device=device)
        for idx in order.split(batch):
            start, length = self.indices[idx].T
            offset = self.offset[idx]
            if training:
                offset = self.crop(offset, length)
            at = offset[:, None] + self.step
            valid = at < length[:, None]
            data = self.frames[start[:, None] + at.minimum(length[:, None] - 1)]
            yield (
                data[:, :, : self.channels],
                self.context[idx],
                valid,
                data[:, :, self.channels :].float() / self.scale,
            )


def objective(logits, truth, valid):
    loss = F.binary_cross_entropy_with_logits(logits, truth, reduction="none")
    weights = logits.new_tensor([1.0, 0.4, 0.4, 0.3])
    return ((loss @ weights) * valid).sum() / valid.sum()


@torch.no_grad()
def evaluate(model, windows, batch, *, remove_stems=False):
    model.eval()
    totals = torch.zeros(8, device=windows.frames.device)
    for x, context, valid, target in windows.batches(batch, False):
        # Use the same positions for the ablation as for the intact signal.
        quiet = (x[..., 2] < 16) & (x[..., (10, 18, 26)].amax(-1) >= 36)
        if remove_stems:
            x[:, :, :32] = 0
        with torch.autocast(x.device.type, torch.bfloat16, enabled=x.is_cuda):
            logits = model(x, context, valid)
        loss = objective(logits, target, valid)
        hits = (logits[..., 0] > 0) & valid
        ref = (target[..., 0] > 0.5) & valid
        totals += torch.stack(
            (
                loss * valid.sum(),
                valid.sum(),
                hits.sum(),
                ref.sum(),
                (hits & ref).sum(),
                (hits & quiet).sum(),
                (ref & quiet).sum(),
                (hits & ref & quiet).sum(),
            )
        )
    total, n, hyp, ref, ok, qhyp, qref, qok = totals.tolist()
    return dict(loss=total / n, f1=2 * ok / (hyp + ref), secondary_f1=2 * qok / max(1, qhyp + qref))


def train(root, out, *, device="cuda", epochs=16, batch=256, lr=0.002):
    torch.manual_seed(7171)
    model = LayerPlanner().to(device)
    train_data = Windows(root, "train", device)
    val_data = Windows(root, "val", device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, fused=device == "cuda", weight_decay=0.02)
    steps = (len(train_data.offset) + batch - 1) // batch
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, lr, epochs * steps, pct_start=0.07, cycle_momentum=False
    )
    best = float("inf")
    start = time.monotonic()
    out.mkdir(exist_ok=True, parents=True)
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = torch.zeros((), device=device)
        for x, context, valid, target in train_data.batches(batch, True):
            with torch.autocast(x.device.type, torch.bfloat16, enabled=x.is_cuda):
                loss = objective(model(x, context, valid), target, valid)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            train_loss += loss.detach()
        result = dict(
            epoch=epoch,
            train=float(train_loss) / steps,
            **evaluate(model, val_data, batch),
            seconds=round(time.monotonic() - start, 1),
        )
        print(json.dumps(result), flush=True)
        if result["loss"] < best:
            best = result["loss"]
            torch.save(dict(model=model.state_dict(), validation=result), out / "best.writing")
            (out / "best.writing").replace(out / "best.pt")
    checkpoint = torch.load(out / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model"])
    print(
        "best",
        checkpoint["validation"],
        "without stems",
        evaluate(model, val_data, batch, remove_stems=True),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--batch", type=int, default=256)
    args = parser.parse_args()
    train(args.data, args.run, epochs=args.epochs, batch=args.batch)
