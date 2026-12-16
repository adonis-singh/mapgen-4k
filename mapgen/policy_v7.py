"""One constrained distribution for teacher forcing, rollout, and policy-gradient replay."""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .events_v7 import ACTIONS, CHORD, DOWN, FAR, FAST_REPEAT_MS, GAP, MAX_JUMP, PRESS, ROW_GAP, SKIP, TAP, UP


@dataclass(frozen=True)
class Sampling:
    temperature: float = 1.0
    min_p: float = 0.0
    density_bias: float = 0.
    hold_bias: float = 0.
    chord_bias: float = 0.
    repeat_cost: float = 0.
    rhythm_temperature: float = 1.
    rapid_cost: float = 0.
    articulation: float = 0.


def gather_rows(rows, at):
    """Index the time dimension of [batch,time,...] without broadcasting the source."""
    b, t = rows.shape[:2]
    base = torch.arange(b, device=rows.device).view((b,) + (1,) * (at.ndim - 1)) * t
    flat = (base + at.clamp(0, t-1)).reshape(-1).long()
    return rows.flatten(0, 1).index_select(0, flat).view(*at.shape, *rows.shape[2:])


def log_distribution(logits, allowed, params, *, scale=1., normalize=True):
    scores = logits.float() / (params.temperature * scale)
    scores = scores.masked_fill(~allowed, -1e9)
    if params.min_p > 0:
        below = scores < (scores.amax(-1, keepdim=True) + math.log(params.min_p))
        scores = scores.masked_fill(below, -1e9)
    return F.log_softmax(scores, dim=-1) if normalize else scores


def selected(logp, choice):
    return logp.gather(-1, choice.long().unsqueeze(-1)).squeeze(-1)


def choose(logp, noise):
    return (logp + noise).argmax(-1)


def advance(actions, now, down, ready, last):
    occupied = (down | (actions == DOWN)) & (actions != UP)
    wait = torch.where(actions == TAP, ROW_GAP, GAP)
    next_ready = torch.where(actions != 0, now.unsqueeze(-1) + wait, ready)
    last = torch.where((actions != 0).any(-1), now, last)
    return occupied, next_ready, last


def state_features(down, ready, last, at):
    elapsed = (at.unsqueeze(-1) - ready).clamp(-1000, 2000)
    return torch.cat((down.float(), elapsed / 500, (elapsed >= 0).float(),
                      torch.log1p((at - last).clamp(0, 3000) / 100).unsqueeze(-1)), dim=-1)


class Grammar(nn.Module):
    def __init__(self):
        super().__init__()
        actions = torch.tensor(ACTIONS, dtype=torch.long)
        bits = torch.tensor([1, 2, 4, 8], dtype=torch.long)
        self.register_buffer("bits", bits, persistent=False)
        self.register_buffer("actions", actions, persistent=False)
        pressed = torch.tensor(PRESS)
        self.register_buffer("press", (pressed * bits).sum(-1), persistent=False)
        self.register_buffer("pressed_lanes", pressed.float(), persistent=False)
        self.register_buffer("hold", ((actions == DOWN) * bits).sum(-1), persistent=False)
        self.register_buffer("release", ((actions == UP) * bits).sum(-1), persistent=False)
        self.register_buffer("chord", torch.tensor(CHORD), persistent=False)
        kinds = torch.stack(((actions == DOWN).any(-1), torch.tensor(CHORD)>1))
        self.register_buffer("kinds", kinds.float(), persistent=False)
        self.register_buffer("steps", torch.arange(1, MAX_JUMP + 1), persistent=False)
        self.register_buffer("delta_bias", torch.linspace(1., -1., MAX_JUMP+2), persistent=False)

    def motion(self, tokens, last):
        """Recover the two most recent strikes on each finger and the current burst length."""
        pressed = self.pressed_lanes[tokens.long()].bool()
        recent = torch.where(pressed, last[..., None], -FAR).cummax(1).values
        before = F.pad(recent[:, :-1], (0, 0, 1, 0), value=-FAR)
        prior = torch.where(pressed, before, -FAR).cummax(1).values
        fast = (tokens != 0) & (last - F.pad(last[:, :-1], (1, 0), value=-FAR) < 130)
        chain = fast.float() + (fast & F.pad(fast[:, :-1], (1, 0))).float()
        return recent, prior, chain

    def deltas(self, raw, grid_logits, clock, prev_tick, down, ready, last, end, params, limits=None,
               horizon=None, chain=None, *, rapid_cost=None, rhythm_temperature=None, normalize=True):
        # A release at the last tick is always possible if the opening action was legal.
        candidates = prev_tick.unsqueeze(-1) + self.steps
        times = gather_rows(clock, candidates)
        final = gather_rows(clock, end-1).unsqueeze(-1)
        earliest = torch.maximum(last + ROW_GAP, ready.amin(-1))
        all_ready = torch.where(down, ready, -FAR).amax(-1)
        valid = (candidates < end.unsqueeze(-1)) & (times >= earliest.unsqueeze(-1))
        valid = valid & ((times + ROW_GAP <= final) | (times >= all_ready.unsqueeze(-1)))
        remaining = end-1-prev_tick
        skip = remaining > MAX_JUMP
        if limits is not None:
            capacity, deadlines = limits
            due = torch.where(down, deadlines, FAR).amin(-1)
            t = times.unsqueeze(-1)
            free = (t >= ready.unsqueeze(-2)) & (t <= deadlines.unsqueeze(-2))
            must_release = down.unsqueeze(-2) & (t + ROW_GAP > deadlines.unsqueeze(-2))
            valid &= free.any(-1) & (~must_release | free).all(-1)
            valid &= (times <= due.unsqueeze(-1)) & (gather_rows(capacity, candidates) > 0)
            skip &= times[..., -1] < due
        stop = (~skip) & ~down.any(-1)
        allowed = torch.cat((valid, skip.unsqueeze(-1), stop.unsqueeze(-1)), dim=-1)
        if horizon is not None:
            # A skip may cross genuine silence. Never skip an audible phrase that has a legal action.
            within = torch.cat((candidates <= horizon.unsqueeze(-1),
                                (prev_tick + MAX_JUMP < horizon).unsqueeze(-1),
                                (end - 1 <= horizon).unsqueeze(-1)), dim=-1)
            restrict = (allowed & within).any(-1, keepdim=True)
            allowed = allowed & (within | ~restrict)
        rhythm = gather_rows(grid_logits, candidates)
        rc = params.rapid_cost if rapid_cost is None else rapid_cost
        if rapid_cost is not None or params.rapid_cost:
            # Keep pairs of fast gaps playable, then charge for extending them.
            gap = times - last[..., None]
            cost = (.32 + 4.5 * (chain >= 2).float())[..., None] * (gap < 130)
            # A broad acoustic peak can otherwise pay for two near-simultaneous
            # rows. Leave room for closing holds and genuine fast notes.
            rhythm = rhythm - rc * (cost + (90.-gap).clamp_min(0.) * .25)
        logits = raw.float() + F.pad(rhythm, (0, 2)) + params.density_bias * self.delta_bias
        rt = params.rhythm_temperature if rhythm_temperature is None else rhythm_temperature
        return log_distribution(logits, allowed, params, scale=rt, normalize=normalize)

    def action_mask(self, now, down, ready, finish, cap, deadlines=None):
        deadline = finish.unsqueeze(-1) if deadlines is None else deadlines
        ready_lanes = (now.unsqueeze(-1) >= ready) & (now.unsqueeze(-1) <= deadline)
        free = ((ready_lanes & ~down) * self.bits).sum(-1, keepdim=True)
        releasable = ((ready_lanes & down) * self.bits).sum(-1, keepdim=True)
        must = ((down & (now.unsqueeze(-1) + ROW_GAP > deadline)) * self.bits).sum(-1, keepdim=True)
        valid = ((self.press & ~free) == 0) & ((self.release & ~releasable) == 0)
        valid = valid & ((self.release & must) == must)
        can_hold = ((now.unsqueeze(-1) + GAP <= deadline) * self.bits).sum(-1, keepdim=True)
        valid = valid & ((self.hold & ~can_hold) == 0)
        return valid & (self.chord <= cap.unsqueeze(-1)) & ((self.release | self.press) != 0)

    def tokens(self, raw, now, down, ready, finish, cap, delta, params, deadlines=None, prior=None,
               articulation=None, *, repeat_cost=None, rapid_cost=None, articulation_weight=None,
               normalize=True):
        allowed = self.action_mask(now, down, ready, finish, cap, deadlines)
        allowed = torch.where((delta < SKIP).unsqueeze(-1), allowed,
                              (self.release | self.press) == 0)
        scores = raw.float() + params.hold_bias * (self.hold != 0) + params.chord_bias * (self.chord > 1)
        rep = params.repeat_cost if repeat_cost is None else repeat_cost
        rc = params.rapid_cost if rapid_cost is None else rapid_cost
        if repeat_cost is not None or params.repeat_cost:
            # Score every rapid repeat equally. A soft cost leaves musical
            # repetitions possible, and a release gets the longer LN recovery.
            free_ms = now.unsqueeze(-1) - ready
            rushed = (free_ms < FAST_REPEAT_MS - ROW_GAP).float()
            if rapid_cost is not None or params.rapid_cost:
                # The third 180 ms press can be much harder than a single pair.
                rushed = rushed + 5.0 * rc * (now[..., None] - prior < 420.)
            scores = scores - rep * F.linear(rushed, self.pressed_lanes)
        art = params.articulation if articulation_weight is None else articulation_weight
        if articulation is not None and (articulation_weight is not None or params.articulation):
            # A sustain may be more or less likely than usual. The adjustment
            # applies equally to every legal fingering of that musical role.
            mass = F.softmax(scores.masked_fill(~allowed, -1e9), dim=-1)
            prob = F.linear(mass, self.kinds)
            jump = articulation[..., 1] - torch.logit(prob[..., 1], eps=.001)
            adjustment = torch.stack((articulation[..., 0], .13*jump.clamp(-4., 4.)), dim=-1).clamp(-3., 3.)
            change = art * articulation[..., 2:] * adjustment
            scores = scores + change @ self.kinds
        return log_distribution(scores, allowed, params, normalize=normalize)
