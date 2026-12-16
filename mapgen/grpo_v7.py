"""Full-song group-relative post-training with exact replay and a frozen supervised reference."""
from __future__ import annotations

import argparse
import copy
from dataclasses import replace
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from .critic_v7 import audio_context, load_critic
from .corpus_v7 import location
from .data_v7 import audio_arrays, collate, generation_input, to_device
from .evaluate_v7 import blind_benchmark, chord_cap, raw_grid
from .events_v7 import SKIP
from .metrics_v7 import GridEvidence, alignment_score, audio_evidence, gameplay_score, measure
from .policy_v7 import Sampling, gather_rows, selected
from .preferences_v7 import fit, preference_score, preferred_controls
from .analysis_v7 import STYLE
from .sample_v7 import Sampler, cut_batch, events_from_rollout, repeat_batch
from .storage_v7 import FeatureBank
from .timing_v7 import TICKS
from .train_v7 import atomic_save, emit, load_policy, save_model

ACTOR = ("decoder", "phase", "gap", "action", "previous", "input_norm", "out_norm", "jump",
         "now", "reuse", "lanes")


def actor_parameters(model):
    model.freeze_for_inference()
    for name in ACTOR:
        getattr(model, name).requires_grad_(True)
    return [p for p in model.parameters() if p.requires_grad]


def frozen_reference(model):
    """Only trainable tensors need a separate pre-update copy for KL replay."""
    shared = {id(p): p for p in model.parameters() if not p.requires_grad}
    return copy.deepcopy(model, memo=shared).eval().requires_grad_(False)


def actor_state(model):
    return {name: getattr(model, name).state_dict() for name in ACTOR}


def restore_actor(model, state):
    for name in ACTOR:
        getattr(model, name).load_state_dict(state[name])


def relative(x, valid):
    weight = valid.float()/valid.float().sum().clamp_min(1.)
    mean = (x*weight).sum()
    std = ((x-mean).square()*weight).sum().sqrt().clamp_min(.05)
    return ((x-mean)/std).clamp(-3, 3) * valid


def song_advantages(quality, ratings, target):
    """Separate musical quality from the direction of the difficulty correction."""
    whole = torch.ones_like(ratings, dtype=torch.bool)
    delta = ratings - ratings.mean()
    quality = relative(quality, whole)
    # Otherwise easier rolls can win every comparison simply by avoiding peaks.
    # Remove the within-group linear effect of rating from the quality signal.
    slope = (quality @ delta) / (delta @ delta).clamp_min(1e-6)
    residual = quality - slope * delta
    error = ratings - target
    direction = (-error.mean()/2.).clamp(-1, 1)
    tracking = relative(-error.abs(), whole) + .65 * direction * relative(ratings, whole)
    return .60 * residual + .40 * tracking


def distribute_credit(song, local, valid):
    """Local advantages redistribute credit between events within a song."""
    average = (local * valid).sum(1, keepdim=True) / valid.sum(1, keepdim=True).clamp_min(1)
    return (.73 * song[:, None] + local - average) * valid


@torch.no_grad()
def rewards(model, critic, b, mem, trajectory, audio, preference, q):
    context = audio_context(b)
    seq = trajectory["seq"]
    tokens = trajectory["truth"]
    batch, beats, _ = tokens.shape
    tick = seq[..., 0].clamp_min(0)
    beat = tick // TICKS
    action = seq[..., 2]
    g = model.grammar
    valid = trajectory["target"]
    steps = valid & (seq[..., 1] < SKIP)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=context.is_cuda):
        risk = critic(context, tokens, b["nbeat"]).sigmoid()
    risk = risk.amax(-1)
    # Alignment and hold articulation at the sampled event.
    evidence = gather_rows(context.expand(batch, -1, -1).contiguous(), tick)
    energy = evidence[..., 9].clamp(0, 1)
    attack = .70*energy + .18*evidence[..., 11] + .12*evidence[..., 14]
    event = (attack-.34)*(g.press[action] != 0).float()
    event += .35 * (evidence[..., 10]-.50)*(g.hold[action] != 0)
    event += (.25*energy + .45*evidence[..., 12]-.15)*(g.release[action] != 0)
    event -= .16 * (g.chord[action] >= 2) * (energy < .10)
    # Per-beat density vs the music-conditioned phrase plan, averaged across a bar.
    planned = mem["plan"][..., 14] * 10
    duration = b["pulse"][..., 2].neg().exp2() * .4
    observed = g.chord[tokens].float().sum(-1)
    pool = lambda x: F.avg_pool1d(x[:, None], 5, 1, 2, count_include_pad=False)[:, 0]
    phrase = -risk - .20 * (pool(observed) - pool(planned*duration)).abs()
    acoustic = audio_evidence(audio)
    clock = b["grid"][0].cpu().numpy()
    centre = clock[TICKS//2::TICKS]
    evidence_grid = GridEvidence(clock, mem["grid"][0].cpu().numpy())
    profiles, scores, peaks, ratings, holes = [], [], [], [], []
    for chart in events_from_rollout(trajectory):
        notes = chart.notes()
        m, ts, profile = measure(notes, acoustic, clock, profile=True)
        # The planner is frozen throughout RL. Its event distribution is
        # independent of the sampled trajectory and of the human chart.
        quality = gameplay_score(m, q, comfortable=10 <= q <= 14)
        quality += alignment_score(evidence_grid.score(notes))
        scores.append(quality + preference_score(preference, m, q))
        local = np.interp(centre, ts + 7500, profile)
        # Compare a peak with its own map so lowering every section cannot erase a local spike.
        profiles.append(np.maximum(0., local - m["rating"] - .15*q - .8))
        peaks.append(m["peak"])
        ratings.append(m["rating"])
        holes.append(m["hole_seconds"])
    phrase -= .22 * torch.as_tensor(np.array(profiles), device=phrase.device, dtype=torch.float32)
    song = torch.tensor(scores, device=risk.device, dtype=torch.float32) - .55*risk.mean(-1) - .35*risk.amax(-1)
    actual = torch.tensor(ratings, device=risk.device, dtype=torch.float32)
    error = actual - q
    song_adv = song_advantages(song, actual, q)
    phrase_adv = (phrase - phrase.mean(0)) / phrase.std(0, unbiased=False).clamp_min(.12)
    local_adv = gather_rows(phrase_adv.clamp(-2,2), beat)
    advantages = distribute_credit(song_adv, .21*local_adv + .06*relative(event, steps), valid)
    report = dict(reward=float(song.mean()), reward_std=float(song.std(unbiased=False)),
                  q_mae=float(error.abs().mean()), q_bias=float(error.mean()), mean_peak=float(np.mean(peaks)),
                  hole_seconds=float(np.mean(holes)), risk=float(risk.mean()))
    return advantages, report


def joint(logs, seq):
    return selected(logs[0], seq[..., 1]) + selected(logs[1], seq[..., 2])


def update(model, reference, opt, mem, trajectory, advantages, params, *, epsilon=.16,
           kl_weight=.025, updates=2, microbatch=4, max_norm=.5):
    """Score sampled prefixes with gradients and the same dropout-free distribution used on device."""
    if model.training or reference.training:
        raise RuntimeError("Both policies must stay in eval mode")
    size = trajectory["seq"].shape[0]
    reference_params = replace(params, min_p=0.)
    errors = []
    memory = {k: mem[k].float().detach() for k in ("beat", "detail", "motif", "row")}
    ref_cache = {}
    for epoch in range(updates):
        opt.zero_grad(set_to_none=True)
        total = torch.zeros(4, device=advantages.device)
        for i in range(0, size, microbatch):
            sl = slice(i, min(size, i+microbatch))
            z = cut_batch(trajectory, sl)
            seq = z["seq"]
            side = repeat_batch(memory, len(seq))
            valid = z["target"]
            old = z["logp"].sum(-1)
            weight = valid.float()/valid.sum(-1, keepdim=True).clamp_min(1) / size
            # The KL reference has the same legality and temperature, with full support on legal actions.
            if i not in ref_cache:
                with torch.no_grad():
                    ref_cache[i] = reference.replay(z, side, z["true_clock"], reference_params)
            new = model.replay(z, side, z["true_clock"], params)
            diff = joint(new, seq) - old
            if epoch == 0:
                errors.append((diff.detach().abs() * valid).amax())
            ratio = diff.clamp(-20, 20).exp()
            a = advantages[sl]
            pg = -torch.minimum(a * ratio, a * ratio.clamp(1.-epsilon, 1.+epsilon))
            kl = sum((p.exp()*(p-r)).sum(-1) for p,r in zip(new, ref_cache[i], strict=True))
            loss = ((pg + kl * kl_weight) * weight).sum()
            loss.backward()
            with torch.no_grad():
                total += torch.stack((loss.detach(), (pg*weight).sum(), (kl*weight).sum(),
                                      (((ratio-1).abs() > epsilon)*weight).sum()))
        error = torch.stack(errors).max()
        if epoch == 0 and float(error) > .002:
            raise RuntimeError(f"Behavior replay mismatch {float(error)} before first optimizer update")
        norm = torch.nn.utils.clip_grad_norm_(opt.param_groups[0]["params"], max_norm, error_if_nonfinite=True)
        opt.step()
    return dict(loss=float(total[0]), policy=float(total[1]), kl=float(total[2]),
                clipped=float(total[3]), replay_error=float(error), grad=float(norm))


def replay_width(length, budget, limit):
    """Keep the original group and all its actions. Split only gradient replay."""
    if length > budget:
        raise ValueError(f"One trajectory needs {length} events, exceeding --replay-budget {budget}")
    return min(limit, budget // length)


def train(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    if args.vram_fraction:
        torch.cuda.set_per_process_memory_fraction(args.vram_fraction)
    args.out.mkdir(exist_ok=True, parents=True)
    records = {r["id"]:r for r in json.loads((args.root/"compiled.json").read_text())["records"]
               if r["split"]=="train"}
    bank = FeatureBank(args.root)
    pref = fit(json.loads(args.votes.read_text()))
    critic = load_critic(args.critic, "cuda").requires_grad_(False)
    model = load_policy(args.checkpoint)
    actor = actor_parameters(model)
    reference = frozen_reference(model)
    params = Sampling(temperature=args.temperature, min_p=args.min_p)
    order = json.loads((args.root/"rollouts.json").read_text())[:args.steps]
    if len(order)!=args.steps:
        raise ValueError("Prepare enough full-song rollouts before post-training")
    opt = torch.optim.AdamW(actor, lr=args.lr, weight_decay=.01, fused=True)
    print("rollouts", args.steps * args.group, "eligible songs", len({records[k]["audio"] for k in order}),
          "updated parameters", sum(p.numel() for p in actor), flush=True)
    sampler = Sampler(model, args.group, 4096, max_events=args.max_events, params=params)
    dev = Sampler(model, 1, 4096, max_events=16384, params=Sampling())
    best = -float("inf")
    start = time.monotonic()
    initial = 0
    beta = args.kl
    if args.resume:
        saved = torch.load(args.out/"resume.pt", weights_only=True, map_location="cpu", mmap=True)
        restore_actor(model, saved["actor"])
        opt.load_state_dict(saved["optimizer"])
        best, initial, beta = saved["best"], saved["step"], saved["beta"]
        del saved
    for step in range(initial, args.steps+1):
        if not step or step % args.evaluate_every == 0 or step == args.steps:
            metrics, rows = blind_benchmark(model, args.root, args.root/"dev.json", args.seed, sampler=dev)
            (args.out/f"dev_{step:05}.json").write_text(json.dumps(rows, indent=2))
            atomic_save(dict(actor=actor_state(model), step=step, blind=metrics, score=metrics["score"]),
                        args.out/f"actor{step}.pt")
            if metrics["score"] > best:
                best = metrics["score"]
                save_model(model, args.out/"best.pt", phase="grpo", step=step, blind=metrics,
                           score=best, preference=pref)
            emit(args.out, step=step, blind=metrics, best=best)
            if step:
                atomic_save(dict(actor=actor_state(model), optimizer=opt.state_dict(), step=step, best=best, beta=beta),
                            args.out/"resume.pt")
        if step == args.steps:
            break
        r = records[order[step]]
        audio = audio_arrays(args.root, bank, r["audio"])
        audio["beat_prior"] = np.load(location(args.root,"beats",r["audio"],".npy"))
        q = float(r["q"])
        with torch.no_grad():
            timing, _ = raw_grid(model, audio)
            b = to_device(collate([generation_input(audio, timing, q, cap=chord_cap(q))]))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                encoded = model.encode(b)
                if 10 <= q <= 14:
                    prior = (encoded["mu"] * model.scale_style)[0].cpu().numpy()
                    for name, value in preferred_controls(pref, q, prior).items():
                        b["style"][0,STYLE.index(name)] = value
                    b["style"][0,0] = float(np.clip(prior[0],5.,7.))
                mem = model.condition(b, encoded)
            sample = sampler.sample(b, mem, args.seed + 100000 + step)
            advantage, score = rewards(model, critic, b, mem, sample, audio, pref, q)
        width = replay_width(sample["seq"].shape[1], args.replay_budget, args.microbatch)
        stats = update(model, reference, opt, mem, sample, advantage, params, updates=args.updates,
                       microbatch=width, kl_weight=beta)
        stats["replay_batch"] = width
        stats["beta"] = beta
        stats["peak_gb"] = round(torch.cuda.max_memory_reserved()/1e9, 2)
        # A slow KL controller limits drift from the supervised model over thousands of updates.
        controller = np.clip(stats["kl"]/args.target_kl - 1., -.25, .25)
        beta = float(np.clip(beta * np.exp(.08*controller), .02, 5.))
        emit(args.out, step=step+1, audio=r["audio"], q=q, candidates=args.group,
             events=int(sample["target"].sum()), elapsed=time.monotonic()-start, **stats, **score)
    save_model(model, args.out/"last.pt", phase="grpo", step=args.steps, preference=pref)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("critic", type=Path)
    parser.add_argument("votes", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--group", type=int, default=16)
    parser.add_argument("--max-events", type=int, default=8192)
    parser.add_argument("--updates", type=int, default=2)
    parser.add_argument("--microbatch", type=int, default=8, help="Maximum trajectories per replay batch")
    parser.add_argument("--replay-budget", type=int, default=12288, help="Padded events per replay batch")
    parser.add_argument("--evaluate-every", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1.5e-6)
    parser.add_argument("--temperature", type=float, default=1.)
    parser.add_argument("--min-p", type=float, default=0.)
    parser.add_argument("--kl", type=float, default=.08)
    parser.add_argument("--target-kl", type=float, default=.035)
    parser.add_argument("--seed", type=int, default=7117)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--vram-fraction", type=float)
    train(parser.parse_args())


if __name__ == "__main__":
    main()
