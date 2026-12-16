"""Beat-level musical and playability supervision. Time windows always use real seconds."""
from __future__ import annotations

import numpy as np

from .events_v7 import ACTIONS, CHORD, DOWN, MIRROR, PRESS, UP, Events
from .signal_ops import uniform_filter1d
from .timing_v7 import TICKS

WINDOWS = (1, 3, 8, 15, 30)
SECTIONS = ("intro", "verse", "buildup", "drop", "chorus", "breakdown", "outro")
STYLE = ("nps", "burst", "tech", "stamina", "holds", "chords", "jacks", "consistency",
         "layering", "jumpstream", "rolls", "handstream")
STYLE_SCALE = np.array([10, 2, .4, 1, .3, .4, .25, 1, .3, .3, .4, .12], np.float32)
PLAN = tuple(f"{side}_{s}s" for s in WINDOWS for side in ("left", "right")) + (
    "fatigue_left", "fatigue_right", "recovery_left", "recovery_right",
    "note_density", "hold_density", "double_density", "jack_density", "transition", "release_density")
MIRROR_PLAN = np.array(list(np.arange(14) ^ 1) + list(range(14, len(PLAN))))


def _prefix_sums(values):
    sums = np.empty((len(values) + 1, values.shape[1]), np.float64)
    sums[0] = 0
    np.cumsum(values, axis=0, out=sums[1:])
    return sums


def _window_sum_prefix(times, sums, sample, seconds, *, causal=False):
    offset = seconds * (1 if causal else .5)
    begin = np.searchsorted(times, sample - offset)
    end = np.searchsorted(times, sample + seconds - offset)
    return (sums[end] - sums[begin]).astype(np.float32)


def window_sum(times, values, sample, seconds, *, causal=False):
    return _window_sum_prefix(times, _prefix_sums(values), sample, seconds, causal=causal)


def analyse_chart(events: Events, centres_ms, *, full_plan=True):
    """Style targets use physical units. Strain estimates are separate from the exact QSS label."""
    t = events.ms.astype(np.float64) / 1000
    centres = centres_ms / 1000.
    tok = events.tokens
    act = ACTIONS[tok]
    press = PRESS[tok]
    hold = act == DOWN
    release = act == UP
    size = CHORD[tok]
    heads = size > 0
    pressed = press[heads]
    times = t[heads]
    s = size[heads]
    duration = max(1., times[-1] - times[0])
    count = max(1, s.sum())
    nps = count / duration
    prev = np.maximum.accumulate(np.where(press, t[:, None], -100.), axis=0)
    age = t[:, None] - np.vstack([np.full((1, 4), -100.), prev[:-1]])
    gap = np.diff(times, prepend=-100.)
    jack = press & (age < .225)
    layers = np.cumsum(hold.astype(int) - release, axis=0) - hold
    layered = ((layers.sum(1) > 0) & heads)
    # Chord and repeated-finger costs are evaluated in each hand separately.
    pressure = press * (1 + .85 * np.exp(-age / .135)) + hold * .14 + release * .34
    pressure = pressure.reshape(-1, 2, 2).sum(2)
    pressure += .28 * (pressure > 1.9)
    pressure *= 1 + .10 * layers.reshape(-1, 2, 2).sum(2)
    p_sums = _prefix_sums(pressure)
    strain = [_window_sum_prefix(t, p_sums, centres, w) / (6. * w) for w in WINDOWS]
    fatigue = _window_sum_prefix(t, p_sums, centres, 15, causal=True) / 90
    if full_plan:
        recovery = np.maximum(0, fatigue - _window_sum_prefix(t, p_sums, centres, 2, causal=True) / 12)
        hand_change = np.abs(np.diff(pressure, axis=0, prepend=0)).sum(1)
        rates = window_sum(t, np.column_stack((size, hold.sum(1), size == 2, jack.sum(1),
                                              hand_change, release.sum(1))), centres, 2)
        plan = np.column_stack((*strain, fatigue, recovery, rates / np.array([20, 6, 6, 5, 24, 6])))
    else:
        plan = np.column_stack((*strain, fatigue))
    sampled = np.arange(times[0], times[-1] + .25, .5)
    s_sums = _prefix_sums(s[:, None])
    local = _window_sum_prefix(times, s_sums, sampled, 1).ravel()
    sustained = _window_sum_prefix(times, s_sums, sampled, 30).ravel() / 30
    variation = np.std(_window_sum_prefix(times, s_sums, sampled, 8).ravel() / 8) / max(nps, 1)
    pos = events.ticks[heads] % TICKS
    offgrid = ((pos % 12 != 0) & (pos % 8 != 0)).mean()
    irregular = np.mean(np.abs(np.diff(np.log(np.maximum(.025, gap[1:])))) > .44) if len(gap) > 2 else 0
    last_single = np.r_[False, s[:-1] == 1]
    stream = last_single & (gap < .24)
    lanes = pressed.argmax(1)
    di = np.diff(lanes, prepend=-8)
    rolls = (s == 1) & stream & (np.abs(di) == 1) & (di == np.roll(di, 1))
    style = np.array([nps, np.percentile(local, 95) / max(nps, 1), .65*offgrid + .35*irregular,
                      np.percentile(sustained, 75) / max(nps, 1), hold.sum()/count, (s >= 2).mean(),
                      jack.sum()/count, 1/(1+variation), layered.sum()/heads.sum(), ((s==2)&stream).mean(),
                      rolls.mean(), ((s>=3)&stream).mean()], np.float32)
    return style, plan.astype(np.float32)


def pattern_weights(records):
    """Inverse prevalence for the actual LN and pattern annotations, independent of chord count."""
    style = np.array([c["style"] for c in records], np.float32)
    tags = style[:, [4, 6, 8, 9, 10, 11, 2, 3]] >= [.18, .16, .15, .12, .09, .035, .23, 1.16]
    rarity = (tags.mean(0) + .05)**-.5
    pattern = 1 + .25 * (tags * rarity).sum(1)
    q = np.array([r["q"] for r in records])
    quality = np.array([r["quality"] for r in records])
    focus = 1 + 1.8 * ((q >= 9) & (q <= 16)) + .6 * ((q >= 10.5) & (q <= 13.5))
    return (pattern * focus * quality**2).astype(np.float64)


def bar_similarity(vectors):
    """Cosine similarity over groups of four beats, padding only the last bar."""
    n_bars = (len(vectors)+3)//4
    bars = np.pad(vectors, ((0, 4*n_bars-len(vectors)), (0, 0))).reshape(n_bars, -1)
    bars /= np.maximum(1e-6, np.linalg.norm(bars, axis=1, keepdims=True))
    return bars @ bars.T


def phrase_similarity(grid, fast, mid, piano):
    """Match harmony and changes within the beat. Constant loudness is a poor cue for a reprise."""
    def centred(x, floor):
        x = x - x.mean(0)
        return x / max(floor, x.std())

    frames = np.rint(grid[TICKS//8::TICKS//4] / 40).astype(int).clip(0, len(mid)-1).reshape(-1, 4)
    spectra = mid[frames].mean(1, dtype=np.float32) / 24
    keys = piano[frames, :88].max(1).astype(np.float32) / 255
    harmony = np.column_stack((centred(spectra[:, :96], .2), centred(spectra[:, 96:], .2),
                               centred(keys, .06)))
    # Eight positions per beat. Pool 40 ms of spectrum and stem dynamics at each
    # position, then compare their contours independently of the underlying chord.
    i = np.rint(grid[::TICKS//8] / 10).astype(int).reshape(-1, 8)
    patch = fast[(i[..., None] + np.arange(4)).clip(0, len(fast)-1)].mean(2, dtype=np.float32) / 24
    mix = patch[:, :, :64].reshape(len(i), 8, 16, 4).mean(-1)
    stems = patch[:, :, 64:]

    def contour(x):
        change = (x - x.mean(1, keepdims=True)).reshape(len(i), -1)
        return bar_similarity(change - change.mean(0))

    return .50*bar_similarity(harmony) + .25*(contour(mix) + contour(stems))


def analyse_music(grid, fast, mid, piano):
    """Weak structure labels use audio only. Match phrases to *earlier* bars within the same recording."""
    centres = grid[TICKS//2::TICKS]
    i = np.clip(np.rint(centres / 10).astype(int), 0, len(fast)-1)
    z = fast.astype(np.float32) / 24
    energy = uniform_filter1d(z[:, :64].mean(1), 100)[i]
    stems = uniform_filter1d(z[:, 64::4], 50, axis=0)[i]
    flux = uniform_filter1d(z[:, 65::4], 50, axis=0)[i]
    dominant = (stems + .75 * flux).argmax(1)
    strength = (energy - np.median(energy)) / max(.2, energy.std())
    smooth = uniform_filter1d(strength, 8)
    j = np.arange(len(centres))
    change = smooth[(j + 4).clip(max=len(j)-1)] - smooth[(j-4).clip(min=0)]
    single = phrase_similarity(grid, fast, mid, piano)
    n_bars = len(single)
    # Compare contiguous multi-bar phrases, not isolated frames.
    sim = single.copy()
    sim[1:, 1:] += .5 * single[:-1, :-1]
    sim[:-1, :-1] += .35 * single[1:, 1:]
    sim /= 1.85
    sim[np.triu_indices(n_bars, k=-2)] = -1.
    prev = sim.argmax(1)
    confidence = sim.max(1)[j//4]
    recall = np.where(confidence > .38, prev[j//4]*4 + j%4, -1).astype(np.int32)
    section = np.full(len(j), 1)
    section[smooth < -.85] = 5
    section[(change > .6) & (smooth < .4)] = 2
    section[(change > .6) & (smooth >= .4)] = 3
    section[(confidence > .38) & (smooth > .05)] = 4
    section[j < min(16, len(j)//10)] = 0
    section[j >= len(j)-min(12, len(j)//12)] = 6
    structure = np.column_stack((section, dominant, strength, change, confidence.clip(0),
                                 np.maximum(0, change), np.maximum(0, -change)))
    return structure.astype(np.float32), recall


def motif_targets(known, recall):
    rows = known.reshape(-1, TICKS)
    past = rows[recall.clip(min=0)]
    common = ((past != 0) & (rows != 0)).sum(1)
    denom = np.maximum(1, (rows != 0).sum(1))
    same = ((past == rows) & (rows != 0)).sum(1)
    mirrored = ((MIRROR[past] == rows) & (rows != 0)).sum(1)
    kind = np.where(same >= .6*denom, 0, np.where(mirrored >= .6*denom, 1,
                    np.where(common >= .5*denom, 2, 3)))
    return np.where(recall >= 0, kind, -1).astype(np.int8)
