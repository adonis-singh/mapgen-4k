"""Sparse, simultaneous tap/down/up events on an elastic 1/48-beat clock."""
from __future__ import annotations

import bisect
from dataclasses import dataclass

import numpy as np

from .timing_v7 import TICKS

EMPTY, TAP, DOWN, UP = range(4)
ACTIONS = ((np.arange(256)[:, None] >> (2 * np.arange(4))) & 3).astype(np.int16)
PRESS = (ACTIONS == TAP) | (ACTIONS == DOWN)
CHORD = PRESS.sum(-1)
MIRROR = (ACTIONS[:, ::-1] @ (4 ** np.arange(4))).astype(np.int64)
GRID_POS_WEIGHTS = (5., 5., 14., 14.)  # any event, press, hold start, release
GAP = 85
ROW_GAP = 24
FAST_REPEAT_MS = 120
MAX_JUMP = 4 * TICKS
SKIP, STOP, BOS = MAX_JUMP, MAX_JUMP + 1, MAX_JUMP + 2
MAX_EVENTS = 8192
FAR = 1_000_000_000.


@dataclass
class Events:
    ticks: np.ndarray
    tokens: np.ndarray
    ms: np.ndarray

    def mirror(self):
        return Events(self.ticks, MIRROR[self.tokens], self.ms)

    def notes(self):
        keys = [-1] * 4
        out = []
        for t, token in zip(self.ms.tolist(), self.tokens.tolist(), strict=True):
            for lane, a in enumerate(ACTIONS[token].tolist()):
                if a == UP:
                    if keys[lane] < 0:
                        raise ValueError(f"unmatched release at {t} in lane {lane}")
                    out.append((keys[lane], lane, int(t)))
                    keys[lane] = -1
                elif a == DOWN or a == TAP:
                    if keys[lane] >= 0:
                        raise ValueError(f"occupied lane {lane} at {t}")
                    if a == DOWN:
                        keys[lane] = int(t)
                    else:
                        out.append((int(t), lane, -1))
        if max(keys) >= 0:
            raise ValueError("unclosed hold")
        return sorted(out)


def nearest(clock, times):
    i = np.searchsorted(clock, times).clip(1, len(clock) - 1)
    return i - (np.abs(times - clock[i-1]) <= np.abs(times - clock[i]))


def limits(clock, duration):
    return int(np.searchsorted(clock, 0)), int(np.searchsorted(clock, duration, side="right"))


def encode(notes, clock, duration):
    """Project training labels onto the playable set; never overwrite the reference notes."""
    first, end = limits(clock, duration)
    finish = int(round(clock[end-1]))
    rows, onsets = {}, []
    holds = []
    following = [10**9] * 4
    heads = []
    for t, lane, tail in sorted(np.asarray(notes).tolist()):
        t, lane, tail = int(t), int(lane), int(tail)
        if t < 0 or t > duration:
            continue
        if not onsets or t - onsets[-1] >= ROW_GAP:
            onsets.append(t)
            rows[t] = 0
        start = onsets[-1]
        if rows[start] & (3 << (2 * lane)):
            continue
        rows[start] |= TAP << (2 * lane)
        heads.append((start, lane, tail))
    for start, lane, tail in reversed(heads):
        latest = min(finish, following[lane] - GAP)
        following[lane] = start
        if tail > start and latest >= start + GAP:
            holds.append((min(tail, latest), start, latest, lane))
    # Prefer an exact chord boundary over a nearly coincident release in another lane.
    times = onsets.copy()
    for desired, start, latest, lane in sorted(holds):
        lo = start + GAP
        desired = max(lo, desired)
        i = bisect.bisect_left(times, desired)
        left = times[i - 1] if i else -10**9
        right = times[i] if i < len(times) else 10**9
        options = [t for t in (left, right) if lo <= t <= latest and abs(t - desired) < ROW_GAP]
        if options:
            t = min(options, key=lambda x: abs(x - desired))
        elif max(lo, left + ROW_GAP) <= min(latest, right - ROW_GAP):
            t = max(lo, left + ROW_GAP, min(desired, latest, right - ROW_GAP))
            times.insert(i, t)
            rows[t] = 0
        else:
            continue
        rows[start] += (DOWN - TAP) << (2 * lane)
        rows[t] |= UP << (2 * lane)
    ms = np.asarray(times, dtype=np.int32)
    ticks = nearest(clock, ms).clip(first, end - 1).astype(np.int32)
    tokens = np.array([rows[t] for t in times], np.int16)
    if np.any(np.diff(ticks) <= 0):
        raise ValueError("event order cannot be represented by this timing")
    return Events(ticks, tokens, ms)


def sequence(events, first, end):
    """Targets are 0..191 for 1..192 ticks, SKIP for an empty four beats, or STOP."""
    steps = []
    prev = first - 1
    for tick, tok, t in zip(events.ticks.tolist(), events.tokens.tolist(), events.ms.tolist(), strict=True):
        while tick - prev > MAX_JUMP:
            prev += MAX_JUMP
            steps.append((prev, SKIP, 0, -1))
        steps.append((tick, tick - prev - 1, tok, t))
        prev = tick
    while end - 1 - prev > MAX_JUMP:
        prev += MAX_JUMP
        steps.append((prev, SKIP, 0, -1))
    steps.append((prev, STOP, 0, -1))
    return np.asarray(steps, np.int32)


def history(seq, start, ready=None):
    """State immediately before each target. Skips advance the clock without moving fingers."""
    size = len(seq)
    prev = np.empty((size, 3), np.int32)
    prev[0] = (start - 1, BOS, 0)
    prev[1:] = seq[:-1, :3]
    actions = ACTIONS[prev[:, 2]]
    times = np.r_[-FAR, seq[:-1, 3]].astype(np.float32)
    down = np.cumsum((actions == DOWN).astype(np.int32) - (actions == UP), axis=0)
    next_time = np.where(actions != EMPTY, times[:, None] + np.where(actions == TAP, ROW_GAP, GAP), -FAR)
    if ready is not None:
        next_time[0] = ready
    available = np.maximum.accumulate(next_time, axis=0).astype(np.float32)
    last = np.maximum.accumulate(np.where(prev[:, 2] != 0, times, -FAR)).astype(np.float32)
    return prev, down.astype(bool), available, last


def edit_region(notes, clock, duration, start_tick, end_tick):
    """Keep both ends of a crossing LN fixed. Mask all other editable actions."""
    first, end = limits(clock, duration)
    lo, hi = max(first, start_tick), min(end, end_tick)
    if lo >= hi:
        raise ValueError("Empty edit region")
    left = clock[lo]
    right = clock[hi] if hi < len(clock) else duration + 1
    ready = np.full(4, -FAR, np.float32)
    fixed, inside = [], []
    for t, lane, e in notes:
        if left <= t < right and e < right:
            inside.append((t, lane, e))
            continue
        fixed.append((t, lane, e))
        if t < left:
            ready[lane] = max(ready[lane], e + GAP if e > t else t + ROW_GAP)
        if t >= right:
            hi = min(hi, int(np.searchsorted(clock, t - GAP, side="right")))
    if hi <= lo:
        raise ValueError("No room between the fixed events")
    return fixed, inside, lo, hi, ready
