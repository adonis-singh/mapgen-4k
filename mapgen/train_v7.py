"""One training loop for chart pretraining, full audio supervision, and ranked Quaver refinement."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch

from .data_v7 import Charts, collate, epoch_batches, loaded_records, to_device
from .models_v7 import CONFIGS, SCHEMA, Config, MapPolicy


def load_policy(path, device="cuda"):
    saved = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    return policy_from_state(saved, device)


def policy_from_state(saved, device):
    if saved["schema"] != SCHEMA:
        raise ValueError("Incompatible event schema")
    model = MapPolicy(Config(**saved["config"]))
    model.load_state_dict(saved["model"])
    return model.to(device).eval()


def atomic_save(payload, path):
    tmp = path.with_suffix(".writing")
    torch.save(payload, tmp)
    tmp.replace(path)


def save_model(model, path, **meta):
    atomic_save(dict(schema=SCHEMA, config=asdict(model.config),
                     model={k: v.detach().to("cpu", dtype=torch.bfloat16)
                            for k, v in model.state_dict().items()}, **meta), path)


def loaders(root, args):
    audio = args.phase != "charts"
    train = loaded_records(root, "train", audio)
    val = loaded_records(root, "val", audio)
    if args.phase == "quaver":
        train = [r for r in train if r["source"] == "quaver" and r["md5_match"]]
    path = args.out / "split.json"
    if args.resume:
        # Audio extraction may finish more shards while a run is in progress.
        frozen = json.loads(path.read_text())
        by_key = {r["id"]:r for r in train}
        train = [by_key[k] for k in frozen["train"]]
        by_key = {r["id"]:r for r in val}
        val = [by_key[k] for k in frozen["val"]]
    else:
        if args.val_limit:
            val = val[:args.val_limit]
        if not args.benchmark:
            path.write_text(json.dumps({"train":[r["id"] for r in train], "val":[r["id"] for r in val]}))
    if not train or (not val and not args.benchmark):
        raise ValueError(f"Insufficient {args.phase} data: {len(train)} train, {len(val)} validation")
    print(json.dumps(dict(train=len(train), val=len(val), phase=args.phase, size=args.size,
                          unique_train=len({c["audio"] for c in train}), events=sum(r["events"] for r in train),
                          sources={source: sum(c["source"] == source for c in train)
                                   for source in ("quaver", "osu", "etterna")})), flush=True)
    return train, val


def loader(root, records, args, batches, training):
    return torch.utils.data.DataLoader(
        Charts(root, records, audio=args.phase != "charts", augment=training,
               seed=args.seed, max_events=args.max_events),
        batch_sampler=batches, num_workers=args.workers, collate_fn=collate, pin_memory=True,
        prefetch_factor=2 if args.workers else None, multiprocessing_context="fork" if args.workers else None)


def aggregate(sums, loss, metrics, batch_size):
    for k, v in dict(loss=loss.detach(), **metrics).items():
        sums[k] = sums.get(k, 0) + v.float() * batch_size


def summary(sums, n):
    return {k: round(float(v)/n, 6) for k, v in sums.items()}


def emit(root, **data):
    line = json.dumps(data, allow_nan=False)
    print(line, flush=True)
    with (root/"metrics.jsonl").open("a") as f:
        print(line, file=f)


@torch.no_grad()
def validate(model, records, args):
    model.eval()
    batches = epoch_batches(records, args.budget, args.seed, balance=False)
    stats, count = {}, 0
    for b in loader(args.root, records, args, batches, False):
        batch = to_device(b)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, metrics = model(batch)
        aggregate(stats, loss, metrics, len(b["q"]))
        count += len(b["q"])
    return summary(stats, count)


def train(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    if args.vram_fraction:
        torch.cuda.set_per_process_memory_fraction(args.vram_fraction)
    root = args.out
    root.mkdir(exist_ok=True, parents=True)
    rtrain, rval = loaders(args.root, args)
    schedule = [epoch_batches(rtrain, args.budget, args.seed+i) for i in range(args.epochs)]
    total = sum(math.ceil(len(epoch) / args.accumulate) for epoch in schedule)
    if args.benchmark:
        total = min(total, args.benchmark)
    model = MapPolicy(CONFIGS[args.size]).cuda()
    if args.init:
        checkpoint = torch.load(args.init, map_location="cpu", mmap=True, weights_only=True)
        if checkpoint["schema"] != SCHEMA or checkpoint["config"] != asdict(model.config):
            raise ValueError("Mismatched policy architecture")
        model.load_state_dict(checkpoint["model"])
        del checkpoint
    if args.listener:
        if args.phase != "audio" or args.resume:
            raise ValueError("Initialize the listener only at the start of audio training")
        pretrained = torch.load(args.listener, map_location="cpu", weights_only=True, mmap=True)
        model.listener.load_state_dict(pretrained["listener"])
        print("Listener", args.listener, pretrained["result"], flush=True)
        del pretrained
    count = sum(p.numel() for p in model.parameters())
    print(json.dumps(dict(gpu=torch.cuda.get_device_name(), params=count, steps=total,
                          batches=[len(v) for v in schedule], accumulate=args.accumulate, lr=args.lr)), flush=True)
    groups = [{"params": [p for p in model.parameters() if p.ndim >= 2], "weight_decay": .045},
              {"params": [p for p in model.parameters() if p.ndim < 2], "weight_decay": 0.}]
    opt = torch.optim.AdamW(groups, lr=args.lr, betas=(.9, .965), eps=1e-8, fused=True)
    first, resume, step, best = 0, 0, 0, -float("inf")
    if args.resume:
        saved = torch.load(root/"resume.pt", map_location="cpu", mmap=True, weights_only=True)
        if (saved["schedule"] != [len(x) for x in schedule] or saved["phase"] != args.phase
                or saved["accumulate"] != args.accumulate):
            raise ValueError("The training split or schedule changed since the checkpoint")
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        first, resume, step, best = (saved[k] for k in ("epoch", "batch", "step", "best"))
        torch.set_rng_state(saved["cpu_rng"])
        torch.cuda.set_rng_state(saved["gpu_rng"])
        del saved
    start = time.monotonic()
    run_steps, examples, tokens = 0, 0, 0
    warmup = min(args.warmup, max(1, total//8))
    def save_resume(epoch, taken):
        # Small, atomic export for off-runtime backups while the optimizer checkpoint is written.
        save_model(model, root/"progress.pt", phase=args.phase, step=step, epoch=epoch, batch=taken)
        atomic_save(dict(schema=SCHEMA, epoch=epoch, batch=taken, step=step, best=best,
                         phase=args.phase, schedule=[len(x) for x in schedule], accumulate=args.accumulate,
                         model=model.state_dict(), optimizer=opt.state_dict(),
                         cpu_rng=torch.get_rng_state(), gpu_rng=torch.cuda.get_rng_state()), root/"resume.pt")

    for epoch in range(first, args.epochs):
        model.train()
        stats, seen = {}, 0
        start_batch = resume if epoch == first else 0
        batches = schedule[epoch][start_batch:]
        train_loader = loader(args.root, rtrain, args, batches, True)
        opt.zero_grad(set_to_none=True)
        for index, raw in enumerate(train_loader, start_batch+1):
            batch = to_device(raw)
            group_start = (index-1) // args.accumulate * args.accumulate
            group_end = min(group_start + args.accumulate, len(schedule[epoch]))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, report = model(batch)
            (loss / (group_end-group_start)).backward()
            n = len(raw["q"])
            aggregate(stats, loss, report, n)
            seen += n
            examples += n
            tokens += int(raw["nevent"].sum())
            if index < group_end:
                continue
            step += 1
            run_steps += 1
            alpha = min(1., step/warmup) * (.1+.9*(.5+.5*math.cos(math.pi*max(0., step-warmup)/max(1, total-warmup))))
            for g in opt.param_groups:
                g["lr"] = args.lr * alpha
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., foreach=True)
            if not torch.isfinite(norm) or not torch.isfinite(loss) or loss.detach() > 200:
                raise FloatingPointError(f"invalid loss or gradient at step {step}, {loss.item()} / {norm.item()}")
            opt.step()
            opt.zero_grad(set_to_none=True)
            if step % args.log_every == 0 or run_steps in (1, 5) or step == total:
                elapsed = time.monotonic()-start
                emit(root, step=step, epoch=epoch+1, seen=seen, grad=round(norm.item(), 3),
                     lr=args.lr*alpha, elapsed=round(elapsed, 2), steps_s=round(run_steps/elapsed, 3),
                     charts_s=round(examples/elapsed, 2), events_s=round(tokens/elapsed),
                     peak_gb=round(torch.cuda.max_memory_reserved()/1e9, 2), **summary(stats, seen))
            if args.benchmark and step >= total:
                return
            if args.save_every and step % args.save_every == 0:
                save_resume(epoch, index)
        val = validate(model, rval, args)
        result = dict(phase=args.phase, epoch=epoch+1, step=step, val=val)
        # Chart pretraining has no fitted audio clock. Every audio checkpoint competes on blind generation.
        if args.phase == "charts":
            score = -val["loss"]
        else:
            from .evaluate_v7 import blind_benchmark
            bench, rows = blind_benchmark(model, args.root, args.root/"dev.json", seed=args.seed)
            result["blind"] = bench
            (root/f"dev_{epoch+1:02}.json").write_text(json.dumps(rows, indent=2))
            score = bench["score"]
        result["score"] = score
        if score > best:
            best = score
            save_model(model, root/"best.pt", **result)
        emit(root, **result, best=best)
        save_model(model, root/f"epoch{epoch+1}.pt", **result)
        if epoch + 1 < args.epochs:
            save_resume(epoch+1, 0)
    print("finished", root, "best", best, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--size", choices=CONFIGS, required=True)
    parser.add_argument("--phase", choices=("charts", "audio", "quaver"), required=True)
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--lr", type=float, required=True)
    parser.add_argument("--init", type=Path)
    parser.add_argument("--listener", type=Path, help="Pretrained music encoder from mapgen.train_listener")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--budget", type=int, default=18000)
    parser.add_argument("--accumulate", type=int, default=1, help="Length-packed batches per optimizer update")
    parser.add_argument("--max-events", type=int, default=8192)
    parser.add_argument("--warmup", type=int, default=350)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--save-every", type=int, default=2000)
    parser.add_argument("--benchmark", type=int, default=0, help="Timed, unsaved optimizer iterations")
    parser.add_argument("--val-limit", type=int, default=256)
    parser.add_argument("--vram-fraction", type=float)
    parser.add_argument("--seed", type=int, default=7117)
    train(parser.parse_args())


if __name__ == "__main__":
    main()
