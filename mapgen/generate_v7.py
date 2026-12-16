"""Generate four-key rhythm maps with mapgen or replace a passage in an existing chart."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
import gc
from itertools import chain
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from . import config as C
from .accents_v7 import AcousticClock, features as frame_features, track
from .analysis_v7 import STYLE, STYLE_SCALE, analyse_chart
from .critic_v7 import Critic, audio_context
from .data_v7 import MASK, aligned_audio, collate, generation_input, to_device
from .decode_v7 import decode
from .evaluate_v7 import chord_cap, raw_grid
from .events_v7 import (GRID_POS_WEIGHTS, MAX_EVENTS, ROW_GAP, Events, edit_region, encode, history,
                        limits, sequence)
from .export import ChartDiff, difficulty_label, parse_difficulties, parse_formats, write_mapset
from .layers_v7 import MAX_Q, MIN_Q, STEP, layer_context, layer_features
from .metrics_v7 import (ArticulationEvidence, GridEvidence, LayerEvidence, alignment_score, audio_evidence, gameplay_score,
                         measure, phrase_pressure)
from .policy_v7 import Sampling, gather_rows
from .phrases_v7 import PhrasePool, Reprises
from .preferences_v7 import preference_score, preferred_controls
from .prepare_v2 import parse_qua
from .sample_v7 import Sampler, events_from_rollout, repeat_batch
from .timing_v7 import TICKS, clock_grid
from .train_v7 import policy_from_state
from .train_layers_v7 import LayerPlanner

ROOT = C.MODEL_ROOT / "mapgen"
DEFAULT_SEED = 7171
DEFAULT_REWRITES = 5


def extract_audio(path, weights, device="cuda", chunks=6, *, on_cpu_done=None, recognize=True, progress=None):
    from .audio_v7 import SpectralFeatures
    from .audio_v4 import release_demucs
    from .transcribe_v7 import extract_acoustics
    from .pulse_v7 import BeatPrior
    stereo = decode(path.read_bytes())
    mono = stereo.mean(0)

    def _cpu_task():
        transcription = extract_acoustics(mono, 44100, weights)
        extra = on_cpu_done() if on_cpu_done is not None else None
        return transcription, extra

    with ThreadPoolExecutor(max_workers=1) as pool:
        acoustics = pool.submit(_cpu_task)
        prior = BeatPrior(weights, device)(stereo)
        extractor = SpectralFeatures(device, chunks)
        fast, mid = extractor([stereo], measure_voice=recognize)[0]
        if recognize:
            voice_share = extractor.voice_share
        del extractor
        release_demucs()
        gc.collect()
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()
        transcription, extra = acoustics.result()
    audio = aligned_audio(fast, mid, transcription["piano"], transcription["flux"])
    result = dict(audio, beat_prior=prior)
    if recognize:
        from .speech import landmarks, speech_candidate, word_starts
        if speech_candidate(prior, voice_share):
            if progress:
                progress("Finding speech and pauses")
            words = word_starts(mono, 44100, device)
            events = landmarks(fast, words)
            if len(words) >= 3 and len(events) >= 8:
                result["speech"] = events
            if str(device).startswith("cuda"):
                torch.cuda.empty_cache()
    return (result, extra) if on_cpu_done is not None else result


def articulation_cues(grid, instruments, jumps, weight):
    """Compare the odds of a hold on each attack with the typical attack in this song."""
    at = grid[:, ::STEP, 1:3]
    # Undo the positive-class weights before combining the two probabilities.
    planner = torch.sigmoid(at - at.new_tensor(GRID_POS_WEIGHTS[1:3]).log())
    contribution = .4 * weight
    mixed = (1.-contribution) * planner + contribution * torch.sigmoid(instruments[..., :2].float())
    press, hold = mixed.unbind(-1)
    rate = hold.sum(1, keepdim=True) / press.sum(1, keepdim=True).clamp_min(.1)
    gain = torch.logit(hold / press.clamp_min(.05), eps=.004) - torch.logit(rate, eps=.004)
    cues = grid.new_zeros((*grid.shape[:2], 4))
    slots = cues[:, ::STEP]
    slots[..., 0] = gain
    slots[..., 1:3] = torch.as_tensor(jumps, device=grid.device)
    # The full-song planner covers all levels. Taper only the instrument
    # model's contribution outside its training band, separately for jumps.
    slots[..., 3] = weight * slots[..., 2]
    slots[..., 2] = slots[..., 3] + (1.-weight) * (planner[..., 0] / .4).clamp(0, 1)
    return cues


def prefix_state(events, first, left, device, max_steps=256):
    """Populate the causal decoder with the preceding action history as well as future edit context."""
    take = events.ticks < left
    if not np.any(take):
        return None
    before = Events(events.ticks[take], events.tokens[take], events.ms[take])
    seq = sequence(before, first, left)
    prev, down, ready, last = history(seq, first)
    prefix = {}
    for key, x in (("prev", prev), ("down", down), ("ready", ready), ("last", last)):
        prefix[key] = torch.as_tensor(x[-max_steps-1:-1], device=device).unsqueeze(0)
    prefix["last_action"] = torch.as_tensor(prev[-1:, 1:], device=device).view(1,1,2)
    prefix["last_time"] = torch.as_tensor(last[-1:], device=device).view(1,1)
    return prefix


@dataclass
class Candidate:
    notes: list
    score: float
    metrics: dict
    risk: np.ndarray
    windows: np.ndarray
    starts: np.ndarray


def choose_levels(levels, pools):
    """Dynamic programming over adjacent levels, with strictly increasing measured difficulty."""
    scores = np.array([c.score for c in pools[0]])
    links = []
    for i in range(1,len(pools)):
        lower, upper = pools[i-1:i+1]
        previous = np.array([c.metrics["rating"] for c in lower])
        current = np.array([c.metrics["rating"] for c in upper])
        gap = current[None,:] - previous[:,None]
        desired = levels[i] - levels[i-1]
        cost = .32*np.abs(gap - desired)
        cost += .75 * np.abs(np.subtract.outer([c.metrics["holds"] for c in lower],
                                             [c.metrics["holds"] for c in upper]))
        cost += .10 * np.maximum(0.,np.subtract.outer([c.metrics["nps"] for c in lower],
                                                     [c.metrics["nps"] for c in upper])-.5)
        transitions = np.where(gap > 0, scores[:,None] - cost, -np.inf)
        links.append(np.argmax(transitions, axis=0))
        scores = transitions.max(axis=0) + np.array([c.score for c in upper])
    if not np.isfinite(scores).any():
        raise ValueError("No strictly increasing measured difficulty sequence among sampled candidates")
    idx = int(scores.argmax())
    result = [pools[-1][idx]]
    for i in reversed(range(len(links))):
        idx = int(links[i][idx])
        result.append(pools[i][idx])
    return result[::-1]


class Generator:
    def __init__(self, model, critic, preferences, layers, acoustic, group=4, params=Sampling(), max_events=MAX_EVENTS):
        self.model = model.freeze_for_inference(decoder_bf16=True)
        self.critic = critic.eval().requires_grad_(False)
        self.acoustic = acoustic.eval().requires_grad_(False)
        self.layers = layers.eval().requires_grad_(False)
        self.device = model.gap.weight.device
        self.preferences = preferences
        self.group = group
        self.params = params
        self.max_events = max_events
        self.sampler = None
        self._sampling_params = params
        self._level_cache = {}
        self._kv_slot_budget = 88000

    def _amp(self):
        return torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda")

    @torch.no_grad()
    def song(self, audio, timing=None):
        self.audio = audio
        self.frame_features = frame_features(audio["fast"], audio["mid"], audio["flux"], audio["piano"])
        self.frame_cache = {}
        self._level_cache = {}
        if timing is None:
            self.timing, self.timing_meta = raw_grid(self.model, audio)
        else:
            self.timing = np.asarray(timing, np.float64)
            self.timing_meta = dict(bpm=60000/self.timing[0,1], segments=len(timing))
        self.evidence = audio_evidence(audio)
        self.duration = (len(audio["fast"])-1)*10
        self.grid, self.pulse = clock_grid(self.timing, self.duration)
        self.articulation_evidence = ArticulationEvidence(
            audio, self.evidence["active"], self.grid, fixed_timing=timing is not None)
        self.features = layer_features(audio["fast"], audio["mid"], audio["piano"], audio["flux"],
                                       self.grid, self.pulse)
        self.first, self.end = limits(self.grid, self.duration)
        self.base = to_device(collate([generation_input(audio, self.timing, 12)]), self.device)
        self.reprises = Reprises(self.grid, self.base["recall"][0].cpu().numpy(),
                                 self.base["structure"][0,:,4].cpu().numpy(), self.duration)
        with self._amp():
            self.hidden = self.model.encode(self.base)
            recall = self.base["recall"]
            past = gather_rows(self.hidden["x"], recall) * (recall >= 0).unsqueeze(-1)
            self.hidden["song_bias"] = (self.model.form(self.hidden["structure"])
                                        + self.model.recurrent(past))
            self._mask_known_emb = self.model.context(
                self.model.visible(self.base["known"].long()).flatten(-2))
        self.base["known_emb"] = self._mask_known_emb
        self.divisions = np.union1d(self.grid[::TICKS//8], self.grid[::TICKS//12])
        phase = np.arctan2(self.pulse[:, 0], self.pulse[:, 1])
        bars = np.flatnonzero(np.abs(phase) < .02)
        self.bars = bars[self.grid[bars*TICKS] >= 0]
        self.beat_times = self.grid[TICKS//2::TICKS]
        return self.timing_meta

    def _prompt(self, q):
        b = dict(self.base)
        b["q"] = b["q"].new_tensor([q])
        b["cap"] = b["cap"].new_tensor([self.cap])
        latent = dict(self.hidden)
        latent["q"] = torch.stack((b["q"]/20, torch.log1p(b["q"])/3), dim=1)
        pooled = latent["x"].float().mean(1)
        with self._amp():
            prior = self.model.prior(torch.cat((pooled,latent["q"]),-1)).float()
        mu, log_s = prior.chunk(2,-1)
        latent["mu"], latent["log_s"] = torch.nn.functional.softplus(mu), log_s.clamp(-4,1.5)
        return b, latent

    def _styles(self, latent, rng, *, count=None):
        noise = torch.randn((count or self.group,len(STYLE)), device=self.device, generator=rng)
        value = (latent["mu"] + .38 * latent["log_s"].exp() * noise) * self.model.scale_style
        value = value.clamp_min(0.)
        value[:, 2:].clamp_max_(1.)
        value[:, 3] = ((latent["mu"][:,3]+.25*noise[:,3]*latent["log_s"][:,3].exp())).clamp(.05, 2.)
        if self.comfort:
            # Search the entire requested flow range even when the predicted mean lies above it.
            value[:, 0].uniform_(5.,7.,generator=rng)
            value[:, 1].clamp_max_(1.5)
            value[:, 6].clamp_max_(.12)
            value[:, 7].clamp_min_(.8)
        for k, v in self.controls.items():
            value[:, STYLE.index(k)] = v
        return value

    def _score_one(self, notes, risk):
        metrics, starts, windows = measure(notes, self.evidence, self.grid, profile=True, divisions=self.divisions)
        metrics.update(self.grid_evidence.score(notes))
        detail, missed = self.detail.match(notes)
        metrics.update(detail)
        metrics.update(self.accents.score(notes))
        score = gameplay_score(metrics, self.q, comfortable=self.comfort)
        score += alignment_score(metrics)
        metrics["articulation_score"] = self.articulation_evidence.score(notes)
        score += metrics["articulation_score"]
        score += preference_score(self.preferences, metrics, self.q)
        # A flat tolerance around the target systematically picked the easiest
        # acceptable chart. Reward precision, with a steeper cost for outlier peaks.
        score -= .85 * abs(metrics["rating"] - self.q)
        if self.comfort:
            metrics["reprise_match"] = self.reprises.score(notes)
            score += 1.45*metrics["reprise_match"]
            score -= 2.2 * abs(metrics["rating"] - self.q)
            score -= 1.1 * max(0., metrics["peak"] - self.q - 1.)**2
            score -= .30 * max(0., metrics["p90"] - self.q - .9)
        metrics["critic_mean"], metrics["critic_p95"] = float(risk.mean()), float(np.percentile(risk,95))
        score -= .55*metrics["critic_mean"] + .35*metrics["critic_p95"]
        score += self.layer_weight * (3.*metrics["layer_match"] + 1.4*metrics["secondary_coverage"]
                                      - .65*metrics["phrase_error"] - .36*metrics["missed_phrase"]
                                      - .12*min(10., metrics["missed_pulses"]))
        score += self.layer_weight * (7.5*metrics["acoustic_match"] + 4.5*metrics["responsive_accents"])
        risk = risk + self.layer_weight * missed
        if len(notes) >= 8:
            observed, plan = analyse_chart(encode(notes,self.grid,self.duration), self.beat_times)
            # Compare the resulting chart (not just the sampled style code) to the requested controls.
            error = np.abs(observed - self.goal) / self.spread
            score -= (.24 if self.comfort else .10)*float(error[4]) + .035*float(error.mean())
            for key in self.controls:
                score -= .40*float(error[STYLE.index(key)])
            excess = (plan[:, :12] - self.expected_plan[:, :12]).clip(0).max(1)
            metrics["peak_hand_excess"] = float(np.percentile(excess, 99))
            score -= (.40 if self.comfort else .15) * metrics["peak_hand_excess"]
            risk = risk + .3*excess
        return Candidate(notes, float(score), metrics, risk, windows, starts)

    @torch.no_grad()
    def _score(self, charts, grids):
        with self._amp():
            defects = self.critic(self.context, grids, self.base["nbeat"]).sigmoid()
        severity = defects.amax(-1).cpu().numpy()
        return [self._score_one(notes, risk) for notes, risk in zip(charts, severity, strict=True)]

    def _grid(self, events):
        grid = np.zeros(len(self.grid), np.int16)
        grid[events.ticks] = events.tokens
        return grid.reshape(-1,TICKS)

    def _ensure_sampler(self, group, max_events):
        required = len(self.pulse)
        beats = math.ceil(required / 128) * 128
        if (self.sampler is None or self.sampler.group != group
                or required > self.sampler.max_beats or max_events > self.sampler.max_events):
            self.sampler = None
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            self.sampler = Sampler(self.model, group, beats, max_events,
                                   self._sampling_params, record_replay=False, dynamic_params=True)
        else:
            self.sampler._set_params(self._sampling_params)
        return self.sampler

    def _whole_kv_events(self, max_q):
        # Conservative upper bound on sparse event count per song so lockstep multi-level
        # batching stays comfortably inside the shared GPU VRAM budget.
        est = int(self.duration / 1000.0 * (max_q * 0.65 + 4.5)) + 512
        return min(self.max_events, max(2048, math.ceil(est / 256) * 256))

    def _edit_kv_events(self, lo, hi):
        # Hard grammar ceiling: prefix <= 256 plus at most one row per ROW_GAP ms and one skip per 4 beats.
        span_ms = max(0, int(self.grid[min(len(self.grid) - 1, hi * TICKS - 1)] - self.grid[lo * TICKS]))
        ceil_events = 256 + span_ms // ROW_GAP + (hi - lo) // 4 + 64
        return min(self.max_events, max(1536, math.ceil(ceil_events / 256) * 256))

    def _sample(self, latent, b, count, seed, *, fixed=None, ready=None, prefix=None, batch_group=None,
                kv_events=None):
        rng = torch.Generator(device=self.device).manual_seed(seed)
        if fixed is not None and batch_group is not None and batch_group > self.group:
            sampler = self._ensure_sampler(batch_group, kv_events or self.max_events)
            expanded = repeat_batch(latent, batch_group)
            batched = repeat_batch({k: b[k] for k in ("style", "cap", "pulse", "nbeat", "recall")},
                                   batch_group)
            batched["known"] = b["known"]
            if "known_emb" in b:
                batched["known_emb"] = b["known_emb"]
            candidates = []
            sub = batch_group // self.group
            for i in range(0, count // self.group, sub):
                styles = torch.cat([self._styles(latent, rng) for _ in range(sub)], dim=0)
                with self._amp():
                    mem = self.model.condition(batched, expanded, styles)
                mem["row"] = mem["row"] + self.guidance
                mem["articulation"] = self.articulation
                seeds = [seed + i + j for j in range(sub)]
                rollout = sampler.sample(b, mem, seeds, initial_ready=ready, prefix=prefix, fixed=fixed,
                                         item_params=self._sampling_params, rng_events=self.max_events)
                charts = [e.notes() for e in events_from_rollout(rollout)]
                combined = [sorted(fixed + x) for x in charts]
                candidates.extend(self._rescore(combined))
            return candidates
        sampler = self._ensure_sampler(self.group, kv_events or self.max_events)
        expanded = repeat_batch(latent, self.group)
        batched = repeat_batch({k:b[k] for k in ("style","cap","pulse","nbeat","recall")}, self.group)
        batched["known"] = b["known"]
        if "known_emb" in b:
            batched["known_emb"] = b["known_emb"]
        candidates = []
        proposal = self.q
        for i in range(count//self.group):
            if i and fixed is None:
                # Close the loop on *measured* QSS. Scoring and all requested controls stay fixed.
                measured = np.median([c.metrics["rating"] for c in candidates[-self.group:]])
                # A steady stream of doubles can score far below the prompt even at a high NPS.
                # Move the prompt far enough to explore a different pattern, keeping QSS fixed.
                change = np.clip(.85 * (self.q-measured), -.4*self.q, .4*self.q)
                proposal = float(np.clip(proposal + change, .4*self.q, min(2.4*self.q, 36.)))
                _,latent = self._prompt(proposal)
                for key in ("q","mu","log_s"):
                    expanded[key] = latent[key].expand(self.group,-1)
            with self._amp():
                mem = self.model.condition(batched, expanded, self._styles(latent, rng))
            mem["row"] = mem["row"] + self.guidance
            mem["articulation"] = self.articulation
            rollout = sampler.sample(b, mem, seed+i, initial_ready=ready, prefix=prefix, fixed=fixed,
                                     item_params=self._sampling_params, rng_events=self.max_events)
            charts = [e.notes() for e in events_from_rollout(rollout)]
            if fixed is None:
                candidates.extend(self._score(charts, rollout["truth"]))
            else:
                combined = [sorted(fixed + x) for x in charts]
                candidates.extend(self._rescore(combined))
        return candidates

    def _sample_levels(self, ordered, indices, candidates, seed, cap, controls, comfortable,
                       *, natural=False):
        """Run independent levels in lockstep while preserving exact per-level QSS feedback and RNG."""
        m = len(indices)
        batch_group = m * self.group
        kv_events = self._whole_kv_events(max(ordered[i] for i in indices))
        states = []
        latents = []
        for idx in indices:
            q = ordered[idx]
            _, latent = self._prepare_level(q, cap, controls[idx] if natural else controls, comfortable)
            if natural and comfortable:
                # Even the busiest exploratory take should resist repeated
                # presses on one attack when the prompts go above Q18.
                self._sampling_params = replace(self._sampling_params,
                                                rapid_cost=max(.55, self._sampling_params.rapid_cost))
            states.append(self._snapshot_level())
            latents.append(latent)
        sampler = self._ensure_sampler(batch_group, kv_events)
        rngs = [torch.Generator(device=self.device).manual_seed(seed + 1000 * idx) for idx in indices]
        proposals = [float(ordered[idx]) for idx in indices]
        pools = [[] for _ in range(m)]
        base_fields = {k: self.base[k] for k in ("style", "pulse", "nbeat", "recall")}
        batched = repeat_batch(base_fields, batch_group)
        batched["known"] = self.base["known"]
        batched["known_emb"] = self._mask_known_emb
        caps = torch.tensor([st["cap"] for st in states for _ in range(self.group)],
                            device=self.device, dtype=self.base["cap"].dtype)
        batched["cap"] = caps
        b_multi = dict(self.base)
        b_multi["cap"] = caps
        expanded = repeat_batch({k: self.hidden[k] for k in ("x", "local", "valid", "structure", "song_bias")},
                                batch_group)
        item_params = [st["sampling_params"] for st in states for _ in range(self.group)]
        guidance = torch.cat([st["guidance"].expand(self.group, -1) for st in states], dim=0)
        articulation = torch.cat([st["articulation"].expand(self.group, -1, -1) for st in states], dim=0)
        for r in range(candidates // self.group):
            q_parts, mu_parts, logs_parts, style_parts = [], [], [], []
            for j in range(m):
                st = states[j]
                self._apply_level(st)
                if r and not natural:
                    measured = np.median([c.metrics["rating"] for c in pools[j][-self.group:]])
                    change = np.clip(.85 * (self.q - measured), -.4 * self.q, .4 * self.q)
                    proposals[j] = float(np.clip(proposals[j] + change, .4 * self.q, min(2.4 * self.q, 36.)))
                    _, latents[j] = self._prompt(proposals[j])
                lat = latents[j]
                q_parts.append(lat["q"].expand(self.group, -1))
                mu_parts.append(lat["mu"].expand(self.group, -1))
                logs_parts.append(lat["log_s"].expand(self.group, -1))
                style_parts.append(self._styles(lat, rngs[j]))
            expanded["q"] = torch.cat(q_parts, dim=0)
            expanded["mu"] = torch.cat(mu_parts, dim=0)
            expanded["log_s"] = torch.cat(logs_parts, dim=0)
            styles = torch.cat(style_parts, dim=0)
            with self._amp():
                mem = self.model.condition(batched, expanded, styles)
            mem["row"] = mem["row"] + guidance
            mem["articulation"] = articulation
            seeds = [seed + 1000 * idx + r for idx in indices]
            rollout = sampler.sample(b_multi, mem, seeds, item_params=item_params, rng_events=self.max_events)
            all_charts = [e.notes() for e in events_from_rollout(rollout)]
            truth = rollout["truth"]
            for j in range(m):
                self._apply_level(states[j])
                lo_s, hi_s = j * self.group, (j + 1) * self.group
                if natural:
                    # Natural arrangements share one reference for musicality.
                    # Do not steer or rank the samples by a numeric target.
                    pools[j].extend(all_charts[lo_s:hi_s])
                else:
                    pools[j].extend(self._score(all_charts[lo_s:hi_s], truth[lo_s:hi_s]))
        return pools

    def _rescore(self, charts):
        tokens = [self._grid(encode(row, self.grid, self.duration)) for row in charts]
        return self._score(charts, torch.as_tensor(np.stack(tokens), device=self.device))

    def _share(self, ordered, pools, cap, controls, comfortable):
        # A good Q12 roll can arise during the Q13.5 search. Re-evaluate the whole
        # chart at its closest requested level, including the Q-conditioned critic.
        pending = [[] for _ in ordered]
        for source, pool in enumerate(pools):
            for chart in pool:
                rating = chart.metrics["rating"]
                dest = min(range(len(ordered)), key=lambda j: abs(ordered[j]-rating))
                if dest != source:
                    pending[dest].append(chart)
        for q, pool, extra in zip(ordered, pools, pending, strict=True):
            if not extra:
                continue
            self._request(q, cap, controls, comfortable)
            legal = [c.notes for c in extra if c.metrics["max_chord"] <= self.cap]
            chunk = max(self.group, 16)
            for i in range(0, len(legal), chunk):
                pool.extend(self._rescore(legal[i:i+chunk]))

    def _weakest(self, current, spans, bars):
        quality = current.risk.astype(np.float64).copy()
        strain = np.interp(self.beat_times, current.starts + 7500, current.windows)
        quality += .80*np.maximum(0.,strain-self.q-1.)
        t = np.array([a for a,l,e in current.notes])
        presses, counts = np.unique(t, return_counts=True)
        if self.comfort:
            rise = phrase_pressure(presses, counts, self.beat_times, self.evidence["active"])
            quality += .50*np.maximum(0., rise-1.5)
            quick = presses[1:][np.diff(presses) < 130]
            quality += .16*(np.searchsorted(quick, self.beat_times + 750) -
                            np.searchsorted(quick, self.beat_times - 750))
        ends = np.maximum.accumulate([max(a,e) for a,l,e in current.notes])
        start = np.r_[0,ends]
        stop = np.r_[t,self.duration]
        live = self.evidence["active"]
        for a,b in zip(start,stop):
            if b-a > 2200 and live[min(len(live)-1,b//10)] - live[max(0,a//10)] > 1.6:
                quality[(self.beat_times >= a)&(self.beat_times < b)] += 3.
        possible = []
        for i, lo in enumerate(self.bars):
            if i + bars > len(self.bars):
                break
            hi = self.bars[i+bars] if i+bars < len(self.bars) else len(quality)
            if hi-lo < 3*bars or any(lo < b and hi > a for a,b in spans):
                continue
            begin = max(0, int(self.grid[lo*TICKS] // 10))
            end = min(len(live)-1, int(self.grid[hi*TICKS-1] // 10))
            if live[end] - live[begin] < .25*(end-begin)/100:
                continue
            possible.append((float(quality[lo:hi].mean()),int(lo),int(hi)))
        return max(possible)[1:] if possible else None

    @torch.no_grad()
    def _edits(self, notes, lo, hi, count, seed, *, ease=0.):
        events = encode(notes, self.grid, self.duration)
        fixed, _, left, right, ready = edit_region(notes,self.grid,self.duration,lo*TICKS,hi*TICKS)
        visible = self._grid(encode(fixed,self.grid,self.duration)).reshape(-1)
        visible[left:right] = np.where(visible[left:right] == 0, MASK, visible[left:right])
        prompt, latent = self._prompt(self.q-ease)
        prompt["known"] = torch.as_tensor(visible,device=self.device).view(1,-1,TICKS)
        prompt.pop("known_emb", None)
        prompt["first"] = prompt["first"].new_tensor([left])
        prompt["end"] = prompt["end"].new_tensor([right])
        prefix = prefix_state(events,self.first,left,self.device)
        batch_group = None
        kv_events = None
        if self.device.type == "cuda" and count > self.group and count % self.group == 0:
            kv_events = self._edit_kv_events(lo, hi)
            # Round batch size down to a divisor of count that fits the KV cache budget.
            for cand_group in (16, 12, 8):
                if cand_group <= count and count % cand_group == 0 and cand_group % self.group == 0:
                    if cand_group * kv_events <= self._kv_slot_budget:
                        batch_group = cand_group
                        break
        candidates = self._sample(latent, prompt, count, seed, fixed=fixed,
                                  ready=torch.as_tensor(ready, device=self.device), prefix=prefix,
                                  batch_group=batch_group, kv_events=kv_events)
        return [c for c in candidates if not c.metrics["illegal"] and c.metrics["max_chord"] <= self.cap]

    def _snapshot_level(self):
        return dict(
            q=self.q, cap=self.cap, controls=self.controls, comfort=self.comfort,
            sampling_params=self._sampling_params, context=self.context, goal=self.goal,
            spread=self.spread, expected_plan=self.expected_plan, grid_evidence=self.grid_evidence,
            accents=self.accents, detail=self.detail, layer_weight=self.layer_weight,
            guidance=self.guidance, articulation=self.articulation,
        )

    def _apply_level(self, st):
        self.q = st["q"]
        self.cap = st["cap"]
        self.controls = st["controls"]
        self.comfort = st["comfort"]
        self._sampling_params = st["sampling_params"]
        self.context = st["context"]
        self.goal = st["goal"]
        self.spread = st["spread"]
        self.expected_plan = st["expected_plan"]
        self.grid_evidence = st["grid_evidence"]
        self.accents = st["accents"]
        self.detail = st["detail"]
        self.layer_weight = st["layer_weight"]
        self.guidance = st["guidance"]
        self.articulation = st["articulation"]

    @torch.no_grad()
    def _prepare_level(self, q, cap, controls, comfortable):
        cache_key = (float(q), cap, tuple(sorted((controls or {}).items())), bool(comfortable))
        cached = self._level_cache.get(cache_key)
        if cached is not None:
            st, b, latent = cached
            self._apply_level(st)
            return b, latent
        self.q = float(q)
        self.cap = (2 if comfortable else chord_cap(q)) if cap is None else cap
        self.controls = controls or {}
        self.comfort = comfortable
        params = replace(self.params, articulation=.35)
        if comfortable:
            # Give recurring passages more consistent rhythms while keeping
            # the full distribution over fingerings and hold articulation.
            params = replace(params, rhythm_temperature=.7, rapid_cost=float(np.clip((19-q)/5, 0., 1.)))
            if "jacks" not in self.controls:
                params = replace(params, repeat_cost=1.7)
        self._sampling_params = params
        b, latent = self._prompt(self.q)
        self.context = audio_context(b)
        self.goal = (latent["mu"] * self.model.scale_style)[0].cpu().numpy()
        self.spread = (latent["log_s"].exp()[0].cpu().numpy().clip(.08, 1.) * STYLE_SCALE)
        if comfortable:
            self.controls = preferred_controls(self.preferences, self.q, self.goal) | self.controls
            self.goal[0] = np.clip(self.goal[0], 5., 7.)
            self.goal[1] = min(self.goal[1], 1.5)
            self.goal[6] = min(self.goal[6], .12)
            self.goal[7] = max(self.goal[7], .80)
        for key, value in self.controls.items():
            self.goal[STYLE.index(key)] = value
        with self._amp():
            centre = torch.as_tensor(self.goal,device=self.device)[None]
            expected = self.model.condition(b, latent, centre)
            self.expected_plan = expected["plan"][0].cpu().numpy()
            self.grid_evidence = GridEvidence(self.grid, expected["grid"][0].cpu().numpy())
            request = layer_context(q, self.goal[0], self.goal[4], self.goal[5])
            signal = torch.as_tensor(self.features, device=self.device)[None]
            valid = torch.ones(signal.shape[:2], dtype=torch.bool, device=self.device)
            logits = self.layers(signal, torch.as_tensor(request, device=self.device)[None], valid)
        key = tuple(request)
        if key not in self.frame_cache:
            self.frame_cache[key] = track(self.acoustic, self.frame_features, request)
        self.accents = self.frame_cache[key]
        self.detail = LayerEvidence(self.grid, self.features, logits[0].cpu().numpy(), self.duration)
        # Taper the secondary model outside its Q7–18 training band.
        self.layer_weight = float(np.clip(1. - max(MIN_Q-q, q-MAX_Q)/3., 0., 1.))
        guide = torch.as_tensor(self.detail.guide(self.grid), device=self.device)
        row_bias, hold_bias = self.articulation_evidence.guide(q)
        self.guidance = self.layer_weight * guide + torch.as_tensor(row_bias, device=self.device)
        self.articulation = articulation_cues(expected["grid"], logits, self.detail.jumps, self.layer_weight)
        if not controls or "holds" not in controls:
            # The sampler applies weight * support * clamp(gain, -3, 3).
            # Encode the combined bias in that form, leaving chord cues intact.
            cue = self.articulation
            pitch = torch.as_tensor(hold_bias, device=self.device) / params.articulation
            gain = cue[..., 0].clamp(-3., 3.) * cue[..., 2] + pitch
            cue[..., 2] = (gain.abs()/3.).clamp_min(1.)
            cue[..., 0] = gain / cue[..., 2]
        self._level_cache[cache_key] = (self._snapshot_level(), b, latent)
        return b, latent

    @torch.no_grad()
    def _request(self, q, cap, controls, comfortable):
        b, latent = self._prepare_level(q, cap, controls, comfortable)
        if self.sampler is None or len(self.pulse) > self.sampler.max_beats:
            self._ensure_sampler(self.group, self.max_events)
        else:
            self.sampler._set_params(self._sampling_params)
        return b, latent

    @torch.no_grad()
    def mapset(self, levels="auto", *, candidates=32, rewrites=DEFAULT_REWRITES, alternatives=16, seed=DEFAULT_SEED,
               cap=None, controls=None, comfortable=None, edit=None, bars=8, progress=None):
        if not 4<=bars<=8:
            raise ValueError("Mask lengths must be four to eight bars")
        # Both lockstep levels and batched edits must use the full requested search.
        if edit is None and (candidates <= 0 or candidates % self.group):
            raise ValueError("Candidate count must be a positive multiple of the decoding group size")
        if (edit is not None or rewrites) and (alternatives <= 0 or alternatives % self.group):
            raise ValueError("Alternative count must be a positive multiple of the decoding group size")
        if isinstance(levels, str):
            from .arrangement import arrange
            if edit is not None:
                raise ValueError("Editing requires a numeric difficulty")
            return [arrange(self, levels, candidates=candidates, seed=seed, cap=cap,
                            controls=controls, comfortable=comfortable, bars=bars, progress=progress,
                            rewrites=rewrites, alternatives=alternatives)]
        if len(set(levels)) != len(levels) or not levels:
            raise ValueError("Provide distinct mapset difficulties")
        ordered = sorted(levels)
        if comfortable is None:
            comfortable = MIN_Q <= ordered[0] and ordered[-1] <= MAX_Q
        if edit is not None:
            notes, bar = edit
            if len(levels)!=1 or not 1<=bar<=len(self.bars):
                raise ValueError("Select one difficulty and an existing bar")
            self._prepare_level(levels[0], cap, controls, comfortable)
            hi = bar-1+bars
            end = self.bars[hi] if hi<len(self.bars) else len(self.pulse)
            choices = self._edits(notes,self.bars[bar-1],end,alternatives,seed)
            changed = [c for c in choices if c.notes != notes]
            if not changed:
                raise ValueError("No legal replacement for this edit span")
            return [(max(changed,key=lambda c:c.score),[])]
        pools = []
        if self.device.type == "cuda" and len(ordered) > 1:
            whole_kv = self._whole_kv_events(ordered[-1])
            max_lockstep = max(1, min(len(ordered), 4, self._kv_slot_budget // (self.group * whole_kv)))
        else:
            max_lockstep = 1
        for start in range(0, len(ordered), max_lockstep):
            indices = list(range(start, min(start + max_lockstep, len(ordered))))
            if progress:
                label = ", ".join(f"Q{ordered[i]:g}" for i in indices)
                progress(f"Generating {label}")
            if len(indices) == 1:
                i = indices[0]
                q = ordered[i]
                b, latent = self._request(q, cap, controls, comfortable)
                batch_pools = [self._sample(latent, b, candidates, seed + 1000 * i)]
            else:
                batch_pools = self._sample_levels(ordered, indices, candidates, seed, cap, controls, comfortable)
            for i, charts in zip(indices, batch_pools, strict=True):
                valid = [x for x in charts if x.metrics["notes"] >= 8 and not x.metrics["illegal"]]
                if not valid:
                    raise ValueError(f"No playable result for Q{ordered[i]}")
                pools.append(valid)
        native = [len(pool) for pool in pools]
        if comfortable:
            if progress:
                progress("Balancing phrases")
            phrases = PhrasePool([c.notes for pool in pools for c in pool], self.grid, self.bars, self.duration,
                                 self.reprises)
            chunk = max(self.group, 16)
            for q, pool in zip(ordered, pools, strict=True):
                self._prepare_level(q, cap, controls, comfortable)
                proposed = list(phrases.proposals(q, self.detail, self.goal, self.accents))
                for j in range(0, len(proposed), chunk):
                    for chart in self._rescore(proposed[j:j+chunk]):
                        if chart.metrics["illegal"] or chart.metrics["close_rows"]:
                            raise ValueError("Invalid phrase boundary")
                        chart.metrics["assembled"] = 1.
                        pool.append(chart)
        assembled = [len(pool)-n for pool, n in zip(pools, native)]
        self._share(ordered, pools, cap, controls, comfortable)
        selected = choose_levels(ordered,pools)
        histories = [[dict(stage="whole", candidates=candidates, shared=len(pool)-n-a, assembled=a,
                           score=c.score, metrics=c.metrics)]
                     for c, pool, n, a in zip(selected, pools, native, assembled, strict=True)]
        for i,q in enumerate(ordered):
            if progress and rewrites:
                progress(f"Refining Q{q:g}")
            self._prepare_level(q, cap, controls, comfortable)
            excluded = []
            for k in range(rewrites):
                best = selected[i]
                span = self._weakest(best, excluded, bars)
                if span is None:
                    break
                lo,hi = span
                centres = best.starts + 7500
                affected = (centres >= self.grid[lo*TICKS]) & (centres <= self.grid[hi*TICKS-1])
                local = best.windows[affected].max(initial=0.)
                ease = min(.25*q, max(0., local-q-2.25)) if comfortable else 0.
                trials = self._edits(best.notes,lo,hi,alternatives,seed+1000*i+10000*(k+1),ease=ease)
                # Include the unchanged passage in the same objective as all edit proposals.
                options = [[c] for c in selected]
                options[i].extend(c for c in trials if c.metrics["notes"]>=8)
                selected = choose_levels(ordered,options)
                choice = selected[i]
                histories[i].append(dict(stage="edit", lo=lo, hi=hi, score=choice.score,
                                         candidates=alternatives,ease=float(ease),accepted=choice is not best,
                                         metrics=choice.metrics))
                excluded.append(span)
        by_q = dict(zip(ordered,zip(selected,histories)))
        return [by_q[q] for q in levels]

    def generate(self, q="auto", **kwargs):
        return self.mapset(q if isinstance(q, str) else [q], **kwargs)[0]


def _load_into(module, state_dict, device, bf16_keys=()):
    target = torch.device(device)
    nb = target.type == "cuda"
    loaded = {
        k: v.to(device=target, dtype=torch.bfloat16 if k in bf16_keys else torch.float32, non_blocking=nb)
        for k, v in state_dict.items()
    }
    module.load_state_dict(loaded, assign=True)
    return module


def _materialize_buffers(actor, critic, layers, acoustic, device):
    from .events_v7 import ACTIONS, MIRROR
    from .policy_v7 import Grammar
    from .accents_v7 import WEIGHTS as ACCENT_WEIGHTS
    target = torch.device(device)
    actor.grammar = Grammar().to(target)
    actor.register_buffer("mirror", torch.tensor(MIRROR, device=target), persistent=False)
    actor.register_buffer("scale_style", torch.tensor(STYLE_SCALE, device=target), persistent=False)
    actor.listener.register_buffer("neighbours", torch.tensor([-2, 0, 2], device=target), persistent=False)
    critic.register_buffer("actions", torch.tensor(ACTIONS, dtype=torch.long, device=target), persistent=False)
    critic.register_buffer("digits", torch.tensor([1, 4, 16, 64], device=target), persistent=False)
    acoustic.register_buffer("odds", torch.tensor(ACCENT_WEIGHTS, device=target), persistent=False)
    for mod in (actor, critic, layers, acoustic):
        if any(t.is_meta for t in chain(mod.parameters(), mod.buffers())):
            raise RuntimeError(f"Unmaterialized meta tensor in {type(mod).__name__}")


def preload_generator(path):
    """Load mmap bundle and build meta-device module shells on CPU without touching GPU memory."""
    from .models_v7 import SCHEMA, Config, MapPolicy
    bundle = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if bundle["schema"] != SCHEMA:
        raise ValueError("Incompatible event schema")
    config = Config(**bundle["config"])
    with torch.device("meta"):
        actor = MapPolicy(config)
        critic = Critic()
        layers = LayerPlanner()
        acoustic = AcousticClock()
    return bundle, actor, critic, layers, acoustic


def load_generator(path, device="cuda", group=4, *, preloaded=None):
    bundle, actor, critic, layers, acoustic = preload_generator(path) if preloaded is None else preloaded
    target = torch.device(device)
    bf16_keys = set()
    if target.type == "cuda":
        for stack_name, stack in (("encoder", actor.encoder), ("planner", actor.planner), ("decoder", actor.decoder)):
            for m_name, m in stack.named_modules():
                if isinstance(m, torch.nn.Linear):
                    bf16_keys.add(f"{stack_name}.{m_name}.weight")
                    if m.bias is not None:
                        bf16_keys.add(f"{stack_name}.{m_name}.bias")
    _load_into(actor, bundle["model"], target, bf16_keys)
    _load_into(critic, bundle["critic"], target)
    _load_into(layers, bundle["layers"], target)
    _load_into(acoustic, bundle["acoustic"], target)
    _materialize_buffers(actor, critic, layers, acoustic, target)
    return Generator(actor, critic, bundle["preference"], layers, acoustic, group=group)


def chart_diffs(levels, results):
    """Named modes report measured difficulty. Custom keeps the requested labels."""
    if isinstance(levels, str):
        (chart, _), = results
        return [ChartDiff(levels.title(), chart.notes, chart.metrics["rating"])]
    return [ChartDiff(difficulty_label(q), chart.notes, q)
            for q, (chart, _) in zip(levels, results, strict=True)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=ROOT/"mapgen.pt",
                        help="mapgen checkpoint (default: %(default)s)")
    parser.add_argument("--weights", type=Path, default=ROOT/"weights")
    difficulty = parser.add_mutually_exclusive_group()
    difficulty.add_argument("--difficulty", default="auto", help="auto (default), easy, hard or a numeric target")
    difficulty.add_argument("--difficulties", help="Comma-separated numeric targets")
    parser.add_argument("--format", default="all")
    parser.add_argument("--out-dir", type=Path, default=Path("out"))
    parser.add_argument("--title")
    parser.add_argument("--artist", default="Unknown")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--group", type=int, default=4)
    parser.add_argument("--candidates", type=int, default=32)
    parser.add_argument("--alternatives", type=int, default=16)
    parser.add_argument("--rewrites", type=int, default=DEFAULT_REWRITES)
    parser.add_argument("--bars", type=int, default=8)
    parser.add_argument("--edit-qua", type=Path)
    parser.add_argument("--bar", type=int)
    parser.add_argument("--comfortable", action=argparse.BooleanOptionalAction,
                        help="Use phrase balancing and finger recovery (default for Q7–18 mapsets)")
    parser.add_argument("--max-chord", type=int, choices=range(1,5))
    parser.add_argument("--bpm", type=float)
    parser.add_argument("--offset-ms", type=float, default=0.)
    for name in STYLE:
        parser.add_argument("--"+name, type=float)
    args = parser.parse_args()
    try:
        levels = parse_difficulties(args.difficulty,args.difficulties)
    except ValueError as exc:
        parser.error(str(exc))
    controls = {key:getattr(args,key) for key in STYLE if getattr(args,key) is not None}
    timing = None if args.bpm is None else [[args.offset_ms,60000./args.bpm,4.]]
    edit = None
    if args.edit_qua:
        if isinstance(levels, str) or len(levels)!=1 or args.bar is None or timing is not None:
            parser.error("Editing requires --bar, a single difficulty, and the original .qua timing")
        doc, notes, timing = parse_qua(args.edit_qua.read_text(encoding="utf-8-sig"), human_only=False)
        edit = sorted(notes), args.bar
    t0 = time.monotonic()
    torch.manual_seed(args.seed)
    audio, preloaded = extract_audio(args.audio, args.weights, args.device,
                                     on_cpu_done=lambda: preload_generator(args.checkpoint),
                                     recognize=isinstance(levels, str) and timing is None)
    engine = load_generator(args.checkpoint, args.device, args.group, preloaded=preloaded)
    print(json.dumps(engine.song(audio,timing)),flush=True)
    results = engine.mapset(levels,candidates=args.candidates,rewrites=args.rewrites,
                            alternatives=args.alternatives,seed=args.seed,cap=args.max_chord,
                            controls=controls,comfortable=args.comfortable,edit=edit,bars=args.bars)
    output = chart_diffs(levels, results)
    for diff,(chart,edits) in zip(output,results,strict=True):
        q = diff.rating
        print(json.dumps(dict(q=q, metrics=chart.metrics, stages=edits, elapsed=time.monotonic()-t0)),flush=True)
    paths = write_mapset(args.audio,output,engine.timing,args.out_dir,args.title or args.audio.stem,
                         args.artist,parse_formats(args.format))
    for path in paths.values():
        print(path)


if __name__ == "__main__":
    main()
