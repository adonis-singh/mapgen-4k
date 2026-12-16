"""Select musically coherent paths through complete sampled phrases.

Every event comes from the audio-conditioned policy. A switch may only occur
between phrases with no active hold on either side of the cut.
"""

from __future__ import annotations

import numpy as np

from .events_v7 import GAP, ROW_GAP, nearest
from .rating_v7 import rating_profile
from .timing_v7 import TICKS


class Reprises:
    """Compare only beats whose audio strongly resembles an earlier passage."""

    def __init__(self, clock, recall, confidence, duration):
        self.clock = clock
        indices = np.flatnonzero((recall >= 0) & (confidence >= 0.68))
        within = np.arange(TICKS)[None, :]
        self.later = (indices[:, None] * TICKS + within).ravel()
        self.earlier = (recall[indices, None] * TICKS + within).ravel()
        # The clock pads the first and last partial beat. Never match an
        # audible onset to padding or attach it to a nonexistent phrase.
        use = (clock[self.earlier] >= 0) & (clock[self.later] <= duration)
        self.later, self.earlier = self.later[use], self.earlier[use]
        self.weight = np.repeat(((confidence[indices] - 0.68) / 0.17).clip(0, 1), TICKS)[use]

    def pattern(self, notes):
        # A chord counts as one onset, with an extra unit for each further key.
        a = notes if isinstance(notes, np.ndarray) and notes.dtype == np.int32 and notes.ndim == 2 else np.asarray(notes, np.int32).reshape(-1, 3)
        return np.bincount(nearest(self.clock, a[:, 0]), minlength=len(self.clock)).astype(np.int8)

    def score(self, notes):
        pattern = self.pattern(notes)
        a = pattern[self.earlier]
        b = pattern[self.later]
        hits = 0.6 * ((a > 0) & (b > 0)) + 0.4 * ((a == b) & (a > 0))
        return float(2 * (hits @ self.weight) / max(1.0, ((a > 0).astype(float) + (b > 0)) @ self.weight))

    def links(self, bounds, charts):
        """Pairwise disagreement costs between complete policy takes."""
        pattern = np.stack([self.pattern(notes) for notes in charts])
        a = np.searchsorted(bounds[1:], self.clock[self.earlier])
        b = np.searchsorted(bounds[1:], self.clock[self.later])
        active = ((pattern[:, self.earlier] > 0) | (pattern[:, self.later] > 0)).any(0)
        for i, j in np.unique(np.column_stack((a[active], b[active])), axis=0):
            use = active & (a == i) & (b == j)
            weight = self.weight[use].astype(np.float32)
            left = pattern[:, self.earlier[use]]
            right = pattern[:, self.later[use]]
            cost = 0.0
            for threshold, penalty in ((1, 0.26), (2, 0.14)):
                x = (left >= threshold).astype(np.float32)
                y = (right >= threshold).astype(np.float32)
                cost += penalty * ((x @ weight)[:, None] + (y @ weight)[None, :] - 2 * (x * weight) @ y.T)
            yield i, j, cost


def phrase_bounds(grid, bars, duration):
    # Split just before the downbeat so small timing offsets stay in the same row.
    times = grid[bars[4::4] * TICKS] - ROW_GAP
    return np.r_[0.0, times[(times >= 3000) & (times < duration - 3000)], duration + 1.0]


class PhrasePool:
    """Precompute workloads and compatible transitions once for every level."""

    def __init__(self, charts, grid, bars, duration, reprises):
        self.charts = charts
        self.bounds = bounds = phrase_bounds(grid, bars, duration)
        self.seconds = np.diff(bounds) / 1000.0
        self.reprises = list(reprises.links(bounds, charts))
        n = len(bounds) - 1
        shape = (n, len(charts))
        self.rating = np.zeros(shape)
        self.density = np.zeros(shape)
        self.burst = np.zeros(shape)
        self.holds = np.zeros(shape)
        self.jumps = np.zeros(shape)
        self.penalty = np.zeros(shape)
        self.cuts = np.zeros((n + 1, len(charts)), int)
        self.rows = []
        self._arrs = []
        self.edges = np.zeros((n - 1, len(charts), len(charts)), np.float32)
        # At a seam we need the last two presses of each finger, plus release
        # deadlines and the earliest next row. No seam can cut a hold in half.
        start = np.full((n - 1, len(charts), 4, 2), 1.0e8)
        end = -np.full_like(start, 1.0e8)
        last_up = -np.full_like(start[..., 0], 1.0e8)
        for k, notes in enumerate(charts):
            x = np.asarray(notes, np.int32)
            self._arrs.append(x)
            t, lane, up = x.T
            cuts = self.cuts[:, k] = np.searchsorted(t, bounds)
            rows, counts = np.unique(t, return_counts=True)
            self.rows.append(rows)
            self.density[:, k] = np.diff(cuts) / self.seconds
            self.holds[:, k] = np.histogram(t[up > t], bounds)[0]
            self.jumps[:, k] = np.histogram(rows[counts > 1], bounds)[0]
            one_second = np.searchsorted(t, t + 1000) - np.arange(len(t))
            np.maximum.at(self.burst[:, k], np.searchsorted(bounds, t, side="right") - 1, one_second)
            for i, (a, b) in enumerate(zip(cuts[:-1], cuts[1:])):
                if b - a >= 16:
                    # Use unadjusted strain for excerpts. The short-map discount
                    # applies only when comparing whole songs.
                    self.rating[i, k] = rating_profile(x[a:b])[2][0]
            gap = np.diff(rows)
            rapid = gap < 130
            self.penalty[:, k] = np.histogram(rows[1:][rapid], bounds)[0] * 0.18
            self.penalty[:, k] += 6 * np.histogram(rows[3:][rapid[2:] & rapid[1:-1] & rapid[:-2]], bounds)[0]
            hand = np.zeros(len(rows), int)
            np.bitwise_or.at(hand, np.searchsorted(rows, t), 1 << (lane // 2))
            same = (hand[3:] == hand[2:-1]) & (hand[3:] == hand[1:-2]) & (hand[3:] == hand[:-3])
            confined = same & (hand[3:] != 3) & (rows[3:] - rows[:-3] < 650)
            self.penalty[:, k] += 2.4 * np.histogram(rows[3:][confined], bounds)[0]
            self.penalty[:, k] += 0.35 * np.histogram(rows[counts > 2], bounds)[0]
            for l in range(4):
                times, tails = t[lane == l], up[lane == l]
                ix = np.searchsorted(times, bounds[1:-1])
                prev = np.pad(times.astype(float), (2, 0), constant_values=-1.0e8)
                after = np.pad(times.astype(float), (0, 2), constant_values=1.0e8)
                last_up[:, k, l] = np.r_[-1.0e8, tails][ix]
                end[:, k, l] = np.column_stack((prev[ix + 1], prev[ix]))
                start[:, k, l] = np.column_stack((after[ix], after[ix + 1]))
                chains = times[2:] - times[:-2] < 420
                self.penalty[:, k] += 2 * np.histogram(times[2:][chains], bounds)[0]
                close = (tails[:-1] > 0) & (times[1:] - tails[:-1] < 120)
                self.penalty[:, k] += 3 * np.histogram(times[1:][close], bounds)[0]
        self.penalty /= self.seconds[:, None]
        for i, boundary in enumerate(bounds[1:-1]):
            left, right = end[i, :, None], start[i, None, :]
            up = last_up[i]
            free = up.max(1) < boundary
            join = free[:, None] & free[None, :]
            join &= (right[..., 0] - up[:, None, :] >= GAP).all(-1)
            join &= (right[..., 0] - left[..., 0] >= 120).all(-1)
            join &= (right[..., 0] - left[..., 1] >= 420).all(-1)
            join &= (right[..., 1] - left[..., 0] >= 420).all(-1)
            rest = right[..., 0].min(-1) - np.maximum(left[..., 0], up[:, None, :]).max(-1)
            join &= rest >= ROW_GAP
            self.edges[i] = np.where(join, 0.42 + 1.8 * (rest < 130), np.inf)
            np.fill_diagonal(self.edges[i], 0.0)
            # Moving to or from a new section may change speed. A sudden
            # spike inside an otherwise steady passage should cost more.
            increase = self.density[i + 1, None, :] - self.density[i, :, None]
            self.edges[i] += 0.42 * np.maximum(0.0, increase - 1.5)

    def _path(self, cost):
        value = cost[0]
        links = []
        for i, edge in enumerate(self.edges):
            paths_in = value[:, None] + edge
            links.append(np.argmin(paths_in, axis=0))
            value = paths_in.min(0) + cost[i + 1]
        path = [int(value.argmin())]
        for link in reversed(links):
            path.append(int(link[path[-1]]))
        return tuple(reversed(path))

    def proposals(self, q, detail, goal, accents):
        section = np.searchsorted(detail.time, self.bounds)
        expected = np.diff(np.r_[0.0, np.cumsum(detail.expected)][section]) / self.seconds
        intensity = expected / max(1.0, np.percentile(expected, 65))
        level = np.clip(intensity, 0.0, 1.5)
        target = q + 2.0 * (level - 1.0) - q * np.clip(0.55 - level, 0.0, 0.55)
        density = goal[0] * (1.0 + 0.55 * (level - 1.0))
        # Prefer changes in dynamics which have independent support from audio.
        weight = detail.press + 1.8 * detail.accent + detail.response + 2.0 * detail.exposed
        total = np.diff(np.r_[0.0, np.cumsum(weight)][section])
        error = np.empty_like(self.rating)
        for k, rows in enumerate(self.rows):
            slot = nearest(detail.time, rows)
            matched = np.zeros(len(detail.time))
            matched[slot[np.abs(rows - detail.time[slot]) <= 35.0]] = 1.0
            rewards = np.diff(np.r_[0.0, np.cumsum(weight * matched)][section])
            count = np.diff(np.searchsorted(rows, self.bounds))
            error[:, k] = 1.0 - 2 * rewards / np.maximum(1.0, total + count)
            normal, secondary = accents.match(rows, self.bounds)
            error[:,k] -= normal + .65*secondary
            # Use timing predictions for starts AND releases. Matching a
            # requested number of holds alone doesn't locate a sustained sound.
            heads, _, tails = self._arrs[k].T
            sustained = tails > heads
            for times, prediction in ((heads[sustained], detail.hold), (tails[sustained], detail.release)):
                at = nearest(detail.time, times)
                hits = prediction[at] * (np.abs(times - detail.time[at]) <= 35)
                mass = np.histogram(times, self.bounds, weights=hits)[0]
                expected_count = np.diff(np.r_[0.0, np.cumsum(prediction)][section])
                actual = np.histogram(times, self.bounds)[0]
                error[:, k] -= 2.0 * mass / (1.0 + expected_count + actual)
        musical = self.penalty + 0.5 * np.abs(self.density - density[:, None]) + 4.0 * error
        musical += 0.3 * np.maximum(0.0, self.burst - 0.5 * q - 4.0)
        per_second = self.seconds[:, None]
        musical += 0.45 * abs(self.holds / per_second - self.density * goal[4])
        musical += 0.22 * abs(self.jumps / per_second - self.density * goal[5] / (1.0 + goal[5]))
        # A local excerpt lacks the transitions at its edges. Use the actual
        # full-chart QSS windows to temper hot phrases and adjust the target.
        paths = set()
        midpoints = 0.5 * (self.bounds[1:] + self.bounds[:-1])
        for offset in (-0.65, 0.25, 1.2):
            aim = target + offset
            recurring = np.zeros_like(musical)
            for _ in range(5):
                deviation = self.rating - aim[:, None]
                cost = musical + recurring + np.abs(deviation) + 0.25 * np.maximum(0.0, deviation) ** 2
                path = self._path(cost)
                recurring.fill(0.0)
                for i, j, mismatch in self.reprises:
                    if i == j:
                        recurring[i] += np.diag(mismatch)
                    else:
                        recurring[j] += mismatch[path[i]]
                        recurring[i] += 0.35 * mismatch[:, path[j]]
                notes = [
                    event
                    for i, k in enumerate(path)
                    for event in self.charts[k][self.cuts[i, k] : self.cuts[i + 1, k]]
                ]
                if path not in paths and len(set(path)) >= 2:
                    paths.add(path)
                    yield notes
                rating, starts, windows = rating_profile(notes)
                heat = np.interp(midpoints, starts + 7500.0, windows)
                correction = np.maximum(0.0, heat - q - 0.65)
                aim += np.clip(q - rating, -1.5, 1.5) + 0.6 * correction.mean() - correction
