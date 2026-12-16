"""Audio-guided sampling for unmetered dialogue. No transcript is stored."""
from __future__ import annotations

from dataclasses import replace
import numpy as np
from scipy.ndimage import binary_closing, gaussian_filter1d
from scipy.signal import find_peaks
import torch

from .events_v7 import nearest
from .sample_v7 import events_from_rollout, repeat_batch


def speech_candidate(beat_prior, voice_share):
    # A strong vocal with a clear beat (including rap) stays on the music grid.
    return voice_share > .55 and np.percentile(beat_prior[:, 0].astype(float), 97) < .70


@torch.inference_mode()
def word_starts(mono, sr, device):
    """Recognize CTC word boundaries in overlapping windows with bounded memory."""
    import soxr
    from torchaudio.pipelines import WAV2VEC2_ASR_BASE_960H as bundle

    net = bundle.get_model().eval().to(device)
    rate = bundle.sample_rate
    signal = torch.from_numpy(soxr.resample(mono, sr, rate))
    # One emission every 20 ms. Keep 32 seconds per chunk, with 1 s context.
    stride, width, overlap = rate // 50, 32 * rate, rate
    ids = []
    for pos in range(0, len(signal), width):
        left = max(0, pos - overlap)
        right = min(len(signal), pos + width + overlap)
        emission = net(signal[left:right][None].to(device))[0][0]
        offset = (pos - left) // stride
        ids.extend(emission[offset:offset + width // stride].argmax(-1).cpu().tolist())
    return boundaries(ids, bundle.get_labels().index("|"))


def boundaries(ids, separator):
    starts = []
    inside = False
    for frame, token in enumerate(ids):
        if token == 0:
            continue
        if token == separator:
            inside = False
        elif not inside:
            starts.append(frame * 2)
            inside = True
    return np.asarray(starts, dtype=np.int32)


def landmarks(fast, words):
    """Pick one attack per vocal peak and follow isolated, drawn-out words.

    Times are 10 ms frames. ASR supplies word boundaries, while the voice
    envelope resolves syllables, timing, stress and sustained vowels.
    """
    voice = gaussian_filter1d(fast[:, 76].astype(float) / 24, 1.8)
    noise, loud = np.percentile(voice, [15, 90])
    if not len(words) or loud <= noise:
        return np.empty((0, 3))
    energy = (voice - noise) / (loud - noise)
    mask = binary_closing(energy > .73, np.ones(6))
    windows = np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)
    peaks = find_peaks(energy, distance=11, prominence=.065, height=.79)[0]
    points = []
    for a, b in windows:
        if b - a < 6:
            continue
        pp = peaks[np.searchsorted(peaks, a):np.searchsorted(peaks, b)]
        if not len(pp):
            continue
        count = np.searchsorted(words, b) - np.searchsorted(words, a - 6)
        if b-a >= 39 and count <= 1 and len(pp) <= 2 and np.mean(energy[a:b] > .81) > .75:
            points.append((a + 1, b - 2, 1.))
            continue
        for j, k in enumerate(pp):
            low = pp[j-1] if j else a
            valley = low + np.argmin(energy[low:k+1])
            half = .5 * (energy[k] + energy[valley])
            at = valley + np.argmax(energy[valley:k+1] >= half)
            if j == 0:
                at = min(a + 5, at)
            intensity = np.clip((energy[k] - .79) / .27, 0, 1)
            word = np.exp(-.5 * (np.min(abs(words - at)) / 6) ** 2)
            points.append((at, -1, .55 * intensity + .25 * word + .2 * (j == 0)))

    # Reserve 110 ms around each accepted start, and 90 ms for a release.
    busy = np.zeros(len(energy), bool)
    chosen = []
    for start, end, stress in sorted(points, key=lambda x: -x[2]):
        if busy[start] or (end > 0 and busy[end]):
            continue
        chosen.append((start, end, stress))
        busy[max(0, start-10):start+11] = True
        if end > 0:
            busy[max(0, end-8):end+9] = True
    return np.asarray(sorted(chosen), dtype=float).reshape(-1, 3)


def voice_guide(grid, anchors, device, accent):
    rows = np.full_like(grid, -1000.)
    cues = np.zeros((len(rows), 4), np.float32)
    starts = nearest(grid, anchors[:, 0] * 10)
    held = anchors[:, 1] > 0
    tails = nearest(grid, anchors[held, 1] * 10)
    rows[starts] = anchors[:, 2] * 5.
    rows[tails] = 5.
    cues[starts, 0] = np.where(held, 1., -1.)
    cues[tails, 0] = -1.
    cues[starts, 2] = cues[tails, 2] = 12.
    cues[starts, 1] = np.where((anchors[:, 2] >= accent) & ~held, 4., -4.)
    cues[tails, 1] = -4.
    cues[starts, 3] = cues[tails, 3] = 6.
    # Protect the first sound after each pause and the most stressed syllables.
    stressed = (anchors[:, 2] > .72) | (np.diff(anchors[:, 0], prepend=-100) > 38)
    ticks = starts[stressed]
    deadlines = np.r_[ticks, len(grid)-1][np.searchsorted(ticks, np.arange(len(grid)), side="right")]
    return (torch.as_tensor(rows, device=device), torch.as_tensor(cues, device=device)[None],
            torch.as_tensor(deadlines, device=device)[None])


def voice_score(candidate, anchors, chord_weight, accent):
    """Compare complete model takes, including lane variety and hold releases."""
    m = candidate.metrics
    if not candidate.notes or m["illegal"] or m["close_rows"]:
        return -np.inf
    t, lanes, end = np.asarray(candidate.notes).T
    press, counts = np.unique(t, return_counts=True)
    sounds = anchors[:, 0] * 10
    near = nearest(sounds, press)
    if np.any(np.abs(sounds[near] - press) > 14) or np.any(np.diff(press) < 100):
        return -np.inf
    targets = anchors[anchors[:, 1] > 0, :2] * 10
    holds = np.unique(np.column_stack((t[end>0], end[end>0])), axis=0)
    if len(holds) and (not len(targets) or np.any(np.abs(holds - targets[nearest(targets[:, 0], holds[:, 0])]) > 15)):
        return -np.inf
    stress = anchors[near, 2]
    chords = counts > 1
    bonus = chord_weight * np.sum(chords & (stress >= accent)) - 8 * np.sum(chords & (stress < accent))
    bonus -= 4 * np.sum(np.diff(press[chords]) < 330)
    repeats = (np.diff(lanes) == 0) & (np.diff(t) < 330)
    usage = np.bincount(lanes, minlength=4) / len(lanes)
    pairs = (lanes[2:] == lanes[:-2]) & (np.diff(t)[1:] < 380) & (np.diff(t)[:-1] < 380)
    repeated = np.maximum(0, np.convolve(pairs, np.ones(6), mode="valid") - 3).sum() if len(pairs) >= 6 else 0
    variation = 15.*np.abs(usage - .25).sum() + 1.8*repeated
    return (bonus + 3*stress.sum() + 9*len(holds) - variation - 5*repeats.sum() - .2*m['critic_mean']
            - 4*m['imbalance'] - 2*m['single_hand_runs'] - 3*m['finger_chains'])


@torch.inference_mode()
def arrange_voice(engine, mode, *, candidates, rewrites, alternatives, seed, cap, controls, progress):
    if progress:
        progress("Following the dialogue")
    events = engine.audio["speech"]
    easy = mode == "easy"
    if easy:
        events = events[(events[:, 2] >= .54) | (np.diff(events[:, 0], prepend=-100) > 38)]
    q, chord_weight = {"easy": (8., 0.), "auto": (12., 3.), "hard": (16., 5.)}[mode]
    style = dict(nps=len(events)/(engine.duration/1000), chords={"easy": 0., "auto": .13, "hard": .25}[mode],
                 holds=np.mean(events[:, 1] > 0))
    style.update(controls or {})
    b, latent = engine._prepare_level(q, cap if cap is not None else (1 if easy else 2), style, False)
    accent = .72 if mode == "hard" else .86
    timing, art, deadline = voice_guide(engine.grid, events, engine.device, accent)
    b = dict(b, deadline=deadline)
    params = replace(engine._sampling_params, articulation=1., repeat_cost=4., rapid_cost=0.,
                     rhythm_temperature=1., chord_bias=-1.85)
    # Dialogue has no metrical bar boundaries for rewrites. Spend the same
    # search budget on full takes, keeping the shared GPU allocation bounded.
    total = candidates + rewrites * alternatives
    kv = engine._whole_kv_events(18)
    group = max(g for g in range(1, min(16, engine._kv_slot_budget // kv, total) + 1) if total % g == 0)
    sampler = engine._ensure_sampler(group, kv)
    batch, expanded = repeat_batch(b, group), repeat_batch(latent, group)
    rng = torch.Generator(device=engine.device).manual_seed(seed)
    best = None
    for i in range(total // group):
        with engine._amp():
            styles = engine._styles(latent, rng, count=group)
            mem = engine.model.condition(batch, expanded, styles)
        mem["row"] = .12 * mem["row"] + timing + 4.
        mem["articulation"] = art
        rollout = sampler.sample(b, mem, seed+i, item_params=params, rng_events=engine.max_events)
        notes = [event.notes() for event in events_from_rollout(rollout)]
        for candidate in engine._score(notes, rollout["truth"]):
            candidate.score = voice_score(candidate, events, chord_weight, accent)
            if np.isfinite(candidate.score) and (best is None or candidate.score > best.score):
                best = candidate
    if best is None:
        raise ValueError("No playable take followed the dialogue.")
    return best, [dict(stage="speech", candidates=total, anchors=len(events), score=best.score)]
