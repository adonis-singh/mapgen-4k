"""Choose a chart by musical fit, using difficulty only to explore different interpretations."""
from __future__ import annotations

import numpy as np
import torch

from .metrics_v7 import alignment_score, gameplay_score
from .export import MODES
from .phrases_v7 import PhrasePool


def search_range(accents, detail, evidence, duration):
    """Estimate the range of useful conditioning prompts from two trained planners.

    The frame model estimates distinct attacks independently of the beat clock.
    The instrument planner also sees meter. In unmetered passages use the
    former and discount dense subdivisions under sustained tones.
    """
    seconds = duration / 1000.
    attacks = accents.confidence.sum() / seconds
    pulse = (.5*detail.expected.sum() + .5*np.count_nonzero(accents.confidence >= .22)) / seconds
    weak = evidence.weak.mean()
    rate = attacks + (1.-weak) * (pulse - attacks)
    rate *= 1. - .45 * np.mean(evidence.quiet * evidence.sustain)
    centre = float(np.clip(3. + 2.4*rate, 4., 20.))
    return centre, float(rate)


def musical_score(candidate, reprisal):
    m = candidate.metrics
    if m["illegal"] or m["close_rows"] or m["notes"] < 8:
        return -np.inf
    # Compare local strain to this take's own workload. Neither a fixed NPS
    # floor nor a requested rating should reward filling a pause.
    rating = m["rating"]
    spike = max(0., m["peak"] - rating - 2.)
    score = gameplay_score(m, rating) + alignment_score(m) + m["articulation_score"]
    score += 12*m["acoustic_match"] + 5*m["responsive_accents"] + 3*m["layer_match"]
    score += 1.4*m["secondary_coverage"] + 1.45*reprisal
    score -= .55*m["critic_mean"] + .35*m["critic_p95"]
    score -= .6*m["phrase_error"] + .4*m["missed_phrase"]
    score -= .23*spike**1.5 + .18*max(0., m["sharpest_rise"]-2.)
    score -= 20*m["tight_rows"] + .23*m["rapid_run"] + 2.5*m["rapid_fraction"]
    score -= 14*(m["finger_chains"] + .5*m["single_hand_runs"])/m["notes"]
    t, _, end = np.asarray(candidate.notes).T
    held = end > t
    # A row that consumes one attack twice is especially distracting in
    # free time. Prefer simple taps over flicks masquerading as holds.
    score -= 32.*np.mean(held & (end-t < 220))
    score -= 1.8*np.maximum(0., (end[held]-t[held])/1000.-3.).sum()
    gaps = np.diff(np.unique(t))
    if len(gaps):
        score -= 25.*np.mean(gaps < 90)
    score -= 4.*max(0., m["chord_rate"]-.38)
    return float(score)


def select(takes, mode):
    """Partition measured workloads, then choose for musicality within each band."""
    valid = sorted((c for c in takes if np.isfinite(c.score)), key=lambda c: c.metrics["rating"])
    if not valid:
        raise ValueError("No playable arrangement found")
    ratings = np.array([c.metrics["rating"] for c in valid])
    split = len(valid)//4
    lower, upper = {"easy": (0, max(1, split)), "auto": (split, len(valid)-split),
                    "hard": (len(valid)-max(1, split), len(valid))}[mode]
    best = max(valid[lower:upper], key=lambda c: c.score)
    return best, ratings[lower] if lower else -np.inf, ratings[upper-1] if upper < len(valid) else np.inf


@torch.no_grad()
def arrange(engine, mode, *, candidates, seed, cap, controls, comfortable, bars, progress, rewrites, alternatives):
    if mode not in MODES:
        raise ValueError("Choose auto, easy, hard or numeric difficulties")
    if "speech" in engine.audio:
        from .speech import arrange_voice
        return arrange_voice(engine, mode, candidates=candidates, seed=seed, cap=cap,
                             controls=controls, progress=progress, rewrites=rewrites, alternatives=alternatives)
    if progress:
        progress("Finding the main rhythm")
    comfort = comfortable is not False
    accents, detail = engine._prepare_search_range(cap, controls, comfort)
    centre, rate = search_range(accents, detail, engine.articulation_evidence, engine.duration)
    # Interleave complete samples across conditioning prompts. The actual
    # difficulty comes from measuring the result after generation.
    groups = candidates // engine.group
    width = max(i for i in range(1, min(4, groups)+1) if groups % i == 0)
    prompts = np.linspace(.55, 1.55, width) * centre if width > 1 else [centre]
    prompts = [float(q) for q in prompts]
    style = {"nps": max(1., rate * 1.25), **(controls or {})}
    styles = [{"nps": max(1., rate * (q / centre + .25)), **(controls or {})} for q in prompts]
    if progress:
        progress("Trying different patterns")
    size = engine._whole_kv_events(max(prompts))
    parallel = max(1, min(width, engine._kv_slot_budget // (size * engine.group)))
    charts = []
    for start in range(0, width, parallel):
        indices = list(range(start, min(width, start+parallel)))
        parts = engine._sample_levels(prompts, indices, candidates//width, seed, cap, styles, comfort,
                                     natural=True)
        charts.extend(notes for part in parts for notes in part if len(notes) >= 8)
    if not charts:
        raise ValueError("Not enough distinct notes to play")
    engine._prepare_level(centre, cap, style, comfort)
    if progress:
        progress("Scoring musical timing")
    if comfort and len(engine.bars) >= 4:
        pool = PhrasePool(charts, engine.grid, engine.bars, engine.duration, engine.reprises)
        charts.extend(list(pool.proposals(centre, engine.detail, engine.goal, engine.accents)))

    def rank(c):
        c.score = musical_score(c, c.metrics["reprise_match"])
        return c

    takes = []
    for i in range(0, len(charts), 16):
        takes.extend(rank(c) for c in engine._rescore(charts[i:i+16], for_musical=True))
    best, lower, upper = select(takes, mode)
    engine._finalize_musical(best)
    history = [dict(stage="whole", candidates=candidates, prompts=prompts, score=best.score,
                    metrics=best.metrics)]
    if rewrites and progress:
        progress("Refining phrases")
    spans = []
    for i in range(rewrites):
        span = engine._weakest(best, spans, bars)
        if span is None:
            break
        spans.append(span)
        trials = engine._edits(best.notes, *span, alternatives, seed+10000*(i+1), for_musical=True)
        choices = [rank(c) for c in trials if len(c.notes) >= 8]
        choices = [c for c in choices if lower <= c.metrics["rating"] <= upper]
        chosen = max([best, *choices], key=lambda c:c.score)
        if chosen is not best:
            engine._finalize_musical(chosen)
        history.append(dict(stage="edit", lo=int(span[0]), hi=int(span[1]),
                            accepted=chosen is not best, score=chosen.score, metrics=chosen.metrics))
        best = chosen
    return best, history
