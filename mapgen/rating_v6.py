"""Exact Quaver 4K difficulty rating solver (QSS v0.0.5) and fast chart ergonomics/reward helpers for Mapgen v6."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

# Exact Quaver StrainConstantsKeys constants (QSS v0.0.5)
LN_END_THRESHOLD_MS = 42.0
CHORD_CLUMP_TOL_MS = 8.0

SJACK = (40.0, 320.0, 68.0, 1.17)
TJACK = (40.0, 330.0, 70.0, 1.14)
ROLL = (30.0, 230.0, 55.0, 1.13)
BRACKET = (30.0, 230.0, 56.0, 1.13)

LN_BASE_MULT = 0.6
LN_LAYER_TOL_MS = 60.0
LN_LAYER_THRESH_MS = 93.7
LN_REL_AFTER_MULT = 1.0
LN_REL_BEFORE_MULT = 1.3
LN_TAP_MULT = 1.05

VIBRO_DUR_MS = 88.2
VIBRO_TOL_MS = 88.2
VIBRO_MULT = 0.75
VIBRO_LEN_MULT = 0.3
VIBRO_MAX_LEN = 6.0

ROLL_RATIO_TOL = 2.0
ROLL_RATIO_MULT = 0.25
ROLL_LEN_MULT = 0.6
ROLL_MAX_LEN = 14.0

# 4K mapping: lane 0,1 -> Left (Middle=2, Index=1); lane 2,3 -> Right (Index=1, Middle=2)
_LANE_HAND = (0, 0, 1, 1)
_LANE_FINGER = (2, 1, 1, 2)


@dataclass(slots=True)
class _StrainNode:
    start: float
    end: float
    hand: int
    finger_state: int
    hand_chord: bool = False
    n_objs: int = 1
    action: int = 0  # 0=none, 1=roll, 2=sjack, 3=tjack, 4=bracket
    action_dur: float = 0.0
    action_coeff: float = 1.0
    manip_mult: float = 1.0
    ln_mult: float = 1.0
    total_strain: float = 0.0
    nxt: _StrainNode | None = field(default=None, repr=False)


def _coeff(dur: float, x_min: float, x_max: float, s_max: float, exp: float, avg_nps: float) -> float:
    ratio = max(0.0, 1.0 - (dur - x_min) / (x_max - x_min))
    if ratio == 0.0 and avg_nps < 4.0:
        if avg_nps < 1.0:
            return 0.4
        return avg_nps * 0.266 + 0.134
    return 1.0 + (s_max - 1.0) * (ratio ** exp)


def quaver_4k_rating(notes: list[tuple[int, int, int]], rate: float = 1.0, short_map_adj: bool = True) -> float:
    """Compute exact Quaver 4K difficulty rating for notes = [(start_ms, lane_0_3, end_ms), ...]."""
    n_notes = len(notes)
    if n_notes < 2:
        return 0.0

    ordered = sorted(notes, key=lambda x: (x[0], x[1]))
    map_len = max(max(t, e) for t, _, e in ordered)
    if map_len <= 0:
        return 0.0
    avg_nps = 1000.0 * n_notes / (map_len * (-0.5 * rate + 1.5))

    # Build per-hand chord-merged nodes in O(N) (exact match to QSS 4K ComputeForChords)
    nodes: list[_StrainNode] = []
    last_hand: list[_StrainNode | None] = [None, None]
    for t_ms, lane, end_ms in ordered:
        if not (0 <= lane < 4):
            continue
        hand = _LANE_HAND[lane]
        fs = _LANE_FINGER[lane]
        st = float(t_ms) / rate
        et = (float(end_ms) / rate) if end_ms > t_ms else 0.0
        prev = last_hand[hand]
        if prev is not None and (st - prev.start) <= CHORD_CLUMP_TOL_MS:
            if not (prev.finger_state & fs):
                prev.finger_state |= fs
                prev.n_objs += 1
                prev.hand_chord = True
            continue
        nd = _StrainNode(start=st, end=et, hand=hand, finger_state=fs)
        nodes.append(nd)
        last_hand[hand] = nd

    m = len(nodes)
    if m == 0:
        return 0.0

    # Link next node on same hand with strictly greater StartTime and compute action strain
    next_by_hand: list[_StrainNode | None] = [None, None]
    for i in range(m - 1, -1, -1):
        cur = nodes[i]
        nxt = next_by_hand[cur.hand]
        if nxt is not None and nxt.start > cur.start:
            cur.nxt = nxt
            dur = nxt.start - cur.start
            cur.action_dur = dur
            same = cur.finger_state == nxt.finger_state
            chord = cur.hand_chord or nxt.hand_chord
            jack = (cur.finger_state & nxt.finger_state) != 0
            if not chord and not same:
                cur.action = 1
                cur.action_coeff = _coeff(dur, *ROLL, avg_nps)
            elif same:
                cur.action = 2
                cur.action_coeff = _coeff(dur, *SJACK, avg_nps)
            elif jack:
                cur.action = 3
                cur.action_coeff = _coeff(dur, *TJACK, avg_nps)
            else:
                cur.action = 4
                cur.action_coeff = _coeff(dur, *BRACKET, avg_nps)
        next_by_hand[cur.hand] = cur

    # Roll manipulation (A -> B -> A with >= 2x duration ratio)
    manip_idx = 0
    for cur in nodes:
        found = False
        mid = cur.nxt
        if mid is not None and mid.nxt is not None:
            lst = mid.nxt
            if cur.action == 1 and mid.action == 1 and cur.finger_state == lst.finger_state:
                if cur.action_dur > 0 and mid.action_dur > 0:
                    ratio = max(cur.action_dur / mid.action_dur, mid.action_dur / cur.action_dur)
                    if ratio >= ROLL_RATIO_TOL:
                        dur_mult = 1.0 / (1.0 + (ratio - 1.0) * ROLL_RATIO_MULT)
                        len_mult = 1.0 - (manip_idx / ROLL_MAX_LEN) * (1.0 - ROLL_LEN_MULT)
                        cur.manip_mult = dur_mult * len_mult
                        found = True
                        if manip_idx < ROLL_MAX_LEN:
                            manip_idx += 1
        if not found and manip_idx > 0:
            manip_idx -= 1

    # Jack manipulation (A -> A -> A vibro nerf)
    long_jack = 0
    for cur in nodes:
        found = False
        nxt = cur.nxt
        if nxt is not None and cur.action == 2 and nxt.action == 2:
            dur_val = min(1.0, max(0.0, (VIBRO_DUR_MS + VIBRO_TOL_MS - cur.action_dur) / VIBRO_TOL_MS))
            dur_mult = 1.0 - dur_val * (1.0 - VIBRO_MULT)
            len_mult = 1.0 - (long_jack / VIBRO_MAX_LEN) * (1.0 - VIBRO_LEN_MULT)
            cur.manip_mult = dur_mult * len_mult
            found = True
            if long_jack < VIBRO_MAX_LEN:
                long_jack += 1
        if not found:
            long_jack = 0

    # LN multiplier
    for cur in nodes:
        if cur.end > cur.start:
            dur_val = 1.0 - min(
                1.0, max(0.0, (LN_LAYER_THRESH_MS + LN_LAYER_TOL_MS - (cur.end - cur.start)) / LN_LAYER_TOL_MS)
            )
            mult = 1.0 + dur_val * LN_BASE_MULT
            nxt = cur.nxt
            if nxt is not None:
                if nxt.start < cur.end - LN_END_THRESHOLD_MS and nxt.start >= cur.start + LN_END_THRESHOLD_MS:
                    if nxt.end > cur.end + LN_END_THRESHOLD_MS:
                        mult *= LN_REL_AFTER_MULT
                    elif nxt.end > 0.0:
                        mult *= LN_REL_BEFORE_MULT
                    else:
                        mult *= LN_TAP_MULT
            cur.ln_mult = mult

    # Total strain per node
    strain_sum = 0.0
    for cur in nodes:
        cur.total_strain = cur.action_coeff * cur.manip_mult * cur.ln_mult
        strain_sum += cur.total_strain
    calc_diff = strain_sum / m

    # 1000ms binning + top-40% continuity + 60s short-map adjustment
    map_start = nodes[0].start
    map_end = max(max(nd.start, nd.end) for nd in nodes)
    bin_size = 1000.0
    bins: list[float] = []
    left_i = 0
    right_i = 0
    t_cur = map_start
    while t_cur < map_end:
        while right_i < m - 1 and nodes[right_i + 1].start < t_cur + bin_size:
            right_i += 1
        if left_i >= m:
            bins.append(0.0)
        elif left_i <= right_i and nodes[left_i].start < t_cur + bin_size:
            s_bin = 0.0
            for k in range(left_i, right_i + 1):
                s_bin += nodes[k].total_strain
            bins.append(s_bin / (right_i - left_i + 1))
            left_i = right_i + 1
        else:
            bins.append(0.0)
        t_cur += bin_size

    pos_bins = [b for b in bins if b > 0.0]
    if not pos_bins:
        return 0.0

    cutoff = int(math.floor(len(bins) * 0.4))
    top40 = sorted(bins, reverse=True)[:cutoff]
    easy_cutoff = (sum(top40) / len(top40)) if top40 else 0.0
    if easy_cutoff <= 1e-9:
        return float(calc_diff)

    continuity = sum(math.sqrt(b / easy_cutoff) for b in pos_bins) / len(pos_bins)
    if continuity > 0.85:
        cf = 1.0 - (continuity - 0.85) / (1.00 - 0.85)
        cont_adj = min(1.00, max(0.90, cf * (1.00 - 0.90) + 0.90))
    else:
        cf = 1.0 - (continuity - 0.60) / (0.85 - 0.60)
        cont_adj = min(1.05, max(1.00, cf * (1.05 - 1.00) + 1.00))
    calc_diff *= cont_adj

    if not short_map_adj:
        return float(calc_diff)
    true_drain = len(bins) * continuity * bin_size
    short_adj = min(1.0, max(0.75, 0.25 * math.sqrt(true_drain / 60000.0) + 0.75))
    return float(calc_diff * short_adj)


def windowed_quaver_stats(
    notes: list[tuple[int, int, int]],
    win_ms: float = 15000.0,
    stride_ms: float = 7500.0,
) -> dict[str, float]:
    """Compute sliding-window local Quaver 4K difficulty (without 60s short-map dampening) to catch spikes."""
    if len(notes) < 16:
        return {"peak_15s_rating": 0.0, "p90_15s_rating": 0.0, "window_std": 0.0}
    ordered = sorted(notes, key=lambda x: (x[0], x[1]))
    t_min = float(ordered[0][0])
    t_max = float(max(max(t, e) for t, _, e in ordered))
    if t_max - t_min <= win_ms:
        r = quaver_4k_rating(ordered, short_map_adj=False)
        return {"peak_15s_rating": r, "p90_15s_rating": r, "window_std": 0.0}

    starts: list[float] = []
    t = t_min
    while t + win_ms <= t_max:
        starts.append(t)
        t += stride_ms
    tail_start = max(t_min, t_max - win_ms)
    if not starts or tail_start - starts[-1] > 1000.0:
        starts.append(tail_start)

    win_ratings: list[float] = []
    for t0 in starts:
        t1 = t0 + win_ms
        sub = [
            (int(round(nt - t0)), lane, int(round(min(e, t1) - t0)) if e > nt else -1)
            for nt, lane, e in ordered
            if t0 <= nt < t1
        ]
        if len(sub) >= 16:
            win_ratings.append(quaver_4k_rating(sub, short_map_adj=False))
    if not win_ratings:
        return {"peak_15s_rating": 0.0, "p90_15s_rating": 0.0, "window_std": 0.0}
    arr = np.asarray(win_ratings, dtype=np.float64)
    return {
        "peak_15s_rating": float(arr.max()),
        "p90_15s_rating": float(np.percentile(arr, 90)),
        "window_std": float(arr.std()),
    }


def active_audio_hole_stats(
    notes: list[tuple[int, int, int]],
    fast_100hz: np.ndarray,
    min_hole_ms: float = 3500.0,
) -> dict[str, float]:
    """Detect blank segments (>3.5s) where the underlying mix audio is actively playing."""
    if len(notes) < 2 or len(fast_100hz) < 100:
        return {"active_hole_count": 0.0, "active_hole_sec": 0.0, "max_active_hole_sec": 0.0}
    mix_e = fast_100hz[:, :64].astype(np.float32).mean(axis=-1)
    med = float(np.median(mix_e))
    std = max(0.25, float(np.std(mix_e)))
    active_thresh = med - 0.65 * std

    ordered = sorted(notes, key=lambda x: (x[0], x[1]))
    cur_end = max(ordered[0][0], ordered[0][2])
    n_holes = 0
    tot_sec = 0.0
    max_sec = 0.0
    n_frames = len(mix_e)

    for t, _, e in ordered[1:]:
        gap = t - cur_end
        if gap > min_hole_ms:
            f0 = max(0, min(n_frames - 1, int(cur_end / 10.0)))
            f1 = max(f0 + 1, min(n_frames, int(t / 10.0)))
            active_frac = float((mix_e[f0:f1] > active_thresh).mean())
            if active_frac >= 0.55:
                sec = gap / 1000.0
                n_holes += 1
                tot_sec += sec
                if sec > max_sec:
                    max_sec = sec
        end_i = max(t, e)
        if end_i > cur_end:
            cur_end = end_i

    return {
        "active_hole_count": float(n_holes),
        "active_hole_sec": float(tot_sec),
        "max_active_hole_sec": float(max_sec),
    }


def chart_ergonomics_stats(notes: list[tuple[int, int, int]]) -> dict[str, float]:
    """Fast ergonomic & musical diagnostics used by v6 eval and GRPO rewards."""
    if len(notes) < 4:
        return {
            "overlaps": 0.0,
            "tight_ln_releases": 0.0,
            "lr_imbalance": 0.0,
            "trill_frac": 0.0,
            "unique_4gram": 0.0,
            "max_chord_frac3p": 0.0,
            "hold_ratio": 0.0,
        }
    overlaps = 0
    tight_rel = 0
    left = 0
    holds = 0
    by_lane: list[list[tuple[int, int]]] = [[], [], [], []]
    by_time: dict[int, list[int]] = {}
    for t, l, e in notes:
        if l < 2:
            left += 1
        if e > t:
            holds += 1
        by_lane[l].append((t, max(t, e)))
        by_time.setdefault(t, []).append(l)

    for lane_notes in by_lane:
        lane_notes.sort()
        for i in range(1, len(lane_notes)):
            gap = lane_notes[i][0] - lane_notes[i - 1][1]
            if gap <= 0:
                overlaps += 1
            elif lane_notes[i - 1][1] > lane_notes[i - 1][0] and gap < 80:
                tight_rel += 1

    times_sorted = sorted(by_time.keys())
    masks = [sum(1 << l for l in by_time[t]) for t in times_sorted]
    n_ev = len(masks)
    chords3p = sum(1 for t in times_sorted if len(by_time[t]) >= 3)

    trill_steps = 0
    for i in range(3, n_ev):
        if masks[i] == masks[i - 2] and masks[i - 1] == masks[i - 3] and masks[i] != masks[i - 1]:
            trill_steps += 1
    grams = [tuple(masks[i : i + 4]) for i in range(max(0, n_ev - 3))]
    uniq4 = (len(set(grams)) / len(grams)) if grams else 0.0
    lr_imb = abs(left / len(notes) - 0.5) * 2.0

    return {
        "overlaps": float(overlaps),
        "tight_ln_releases": float(tight_rel) / max(1, holds),
        "lr_imbalance": float(lr_imb),
        "trill_frac": float(trill_steps) / max(1, n_ev - 3),
        "unique_4gram": float(uniq4),
        "max_chord_frac3p": float(chords3p) / max(1, n_ev),
        "hold_ratio": float(holds) / len(notes),
    }


def melody_lane_correlation(
    notes: list[tuple[int, int, int]],
    cqt_25hz: np.ndarray,
) -> float:
    """Correlation between melodic pitch movement (CQT centroid delta) and 4K lane centroid movement."""
    if len(notes) < 16 or len(cqt_25hz) < 8:
        return 0.0
    by_t: dict[int, list[int]] = {}
    for t, l, _ in notes:
        by_t.setdefault(t, []).append(l)
    times = np.array(sorted(by_t.keys()), dtype=np.float64)
    if len(times) < 12:
        return 0.0
    lane_c = np.array([sum(by_t[int(t)]) / len(by_t[int(t)]) for t in times], dtype=np.float64)
    # Use vocal+other 48-bin CQT energy centroid
    idx = np.clip(np.rint(times / 40.0).astype(np.int64), 0, len(cqt_25hz) - 1)
    cqt = np.maximum(0.0, np.asarray(cqt_25hz[idx], dtype=np.float64))
    bins = np.arange(cqt.shape[-1], dtype=np.float64)
    e = cqt.sum(axis=-1)
    pitch_c = (cqt * bins[None, :]).sum(axis=-1) / np.maximum(e, 1e-6)
    dl = np.diff(lane_c)
    dp = np.diff(pitch_c)
    # Weight/filter only active melodic transitions (nonzero pitch change & close in time < 500ms)
    mask = (np.diff(times) < 500.0) & (np.abs(dp) > 0.35) & (e[1:] > np.median(e) * 0.5)
    if mask.sum() < 8:
        return 0.0
    a, b = dl[mask], dp[mask]
    if a.std() < 1e-6 or b.std() < 1e-6:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def motif_consistency_score(
    notes: list[tuple[int, int, int]],
    muq_12hz: np.ndarray,
    timing: np.ndarray,
) -> float:
    """Measure whether 4-bar sections with high audio cosine similarity (>0.88) reuse similar/mirrored 4K motifs."""
    if len(notes) < 32 or len(muq_12hz) < 64 or len(timing) == 0:
        return 0.0
    period_ms = float(np.median(timing[:, 1]))
    bar4_ms = 16.0 * period_ms
    if bar4_ms < 2000.0:
        return 0.0
    song_ms = len(muq_12hz) * 80.0
    n_sec = int(song_ms // bar4_ms)
    if n_sec < 4:
        return 0.0

    # Audio section embeddings (L2-normalized mean MuQ per 4-bar phrase)
    sec_emb = []
    sec_pat = []
    by_t: dict[int, int] = {}
    for t, l, _ in notes:
        by_t[t] = by_t.get(t, 0) | (1 << l)
    ev_t = np.array(sorted(by_t.keys()), dtype=np.float64)
    ev_m = np.array([by_t[int(t)] for t in ev_t], dtype=np.int64)
    # Mirror bitmask table for 4K (0<->3, 1<->2)
    mir = np.array([sum(((m >> l) & 1) << (3 - l) for l in range(4)) for m in range(16)], dtype=np.int64)

    for s in range(n_sec):
        t0, t1 = s * bar4_ms, (s + 1) * bar4_ms
        f0, f1 = int(t0 / 80.0), min(len(muq_12hz), int(t1 / 80.0))
        if f1 <= f0:
            continue
        v = np.asarray(muq_12hz[f0:f1], dtype=np.float32).mean(axis=0)
        nv = float(np.linalg.norm(v))
        if nv < 1e-6:
            continue
        lo, hi = int(np.searchsorted(ev_t, t0)), int(np.searchsorted(ev_t, t1))
        if hi - lo < 8:
            continue
        # Quantize 4-bar phrase into 32 half-beat slots of active 4K bitmask
        slots = np.zeros(32, dtype=np.int64)
        rel = np.clip(((ev_t[lo:hi] - t0) / bar4_ms * 32.0).astype(np.int64), 0, 31)
        for r_i, mk in zip(rel, ev_m[lo:hi]):
            slots[r_i] |= mk
        sec_emb.append(v / nv)
        sec_pat.append(slots)

    if len(sec_emb) < 3:
        return 0.0
    E = np.stack(sec_emb, axis=0)
    sim = E @ E.T
    scores = []
    for i in range(len(sec_emb)):
        for j in range(i + 2, len(sec_emb)):
            if sim[i, j] >= 0.88:
                p1, p2 = sec_pat[i], sec_pat[j]
                active = (p1 > 0) | (p2 > 0)
                if active.sum() < 6:
                    continue
                direct = float((p1[active] == p2[active]).mean())
                mirror = float((mir[p1[active]] == p2[active]).mean())
                scores.append(max(direct, mirror))
    return float(np.mean(scores)) if scores else 0.0
