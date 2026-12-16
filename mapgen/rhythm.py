"""Shared beat coordinates, rhythm context, and lossless four-lane chart state."""

import numpy as np

from .tokens import N_TOKENS, token_lanes

SCHEMA = 2
# Context bins retain local attacks and average over increasingly broad musical spans.
CONTEXT_EDGES = np.array(
    [-4, -2, -1, -0.5, -0.25, -0.125, -0.04, 0.04, 0.125, 0.25, 0.5, 1, 2, 4]
)
RHYTHM_DIM = 16
STATE_DIM = 12
TOKEN_STATES = np.array([token_lanes(t) for t in range(N_TOKENS)], dtype=np.int64)


def timing_array(points):
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or not len(points):
        raise ValueError("timing requires (time_ms, beat_ms, meter) rows")
    if not np.isfinite(points).all() or (points[:, 1:] <= 0).any():
        raise ValueError("invalid tempo or meter")
    points = points[np.argsort(points[:, 0], kind="stable")]
    # The last timing point at a timestamp wins.
    return points[np.r_[np.diff(points[:, 0]) != 0, True]]


def beat_coordinates(times, points):
    points = timing_array(points)
    times = np.asarray(times, dtype=np.float64)
    idx = np.searchsorted(points[:, 0], times, side="right") - 1
    idx = idx.clip(0)
    starts = np.r_[0.0, np.cumsum(np.diff(points[:, 0]) / points[:-1, 1])]
    local = (times - points[idx, 0]) / points[idx, 1]
    return starts[idx] + local, local / points[idx, 2], points[idx, 1]


def rhythm_features(times, points, event_times=None):
    """Only known timing/onset information; no current or future lane labels."""
    times = np.asarray(times, dtype=np.float64)
    beat, bar, period = beat_coordinates(times, points)
    columns = []
    for phase in (beat, 2 * beat, 3 * beat, 4 * beat, bar):
        columns.extend([np.sin(2 * np.pi * phase), np.cos(2 * np.pi * phase)])
    columns.append(np.log2(period / 500).clip(-3, 3))
    if event_times is None:
        columns.extend([np.zeros(len(times)) for _ in range(5)])
    else:
        events = np.asarray(event_times)
        i = np.searchsorted(events, times)
        prev = events[np.maximum(i - 1, 0)]
        nxt = events[np.minimum(i + 1, len(events) - 1)]
        columns.extend(
            [
                np.log1p(np.maximum(0, times - prev) / period),
                np.log1p(np.maximum(0, nxt - times) / period),
            ]
        )
        for radius in (0.5, 2.0, 4.0):
            counts = np.searchsorted(
                events, times + period * radius, side="right"
            ) - np.searchsorted(events, times - period * radius)
            columns.append(np.log1p(counts / (2 * radius)))
    return np.stack(columns, axis=-1).astype(np.float32)


def audio_context(mel, times, points):
    """13 pooled mel bins spanning eight beats, identical at train and inference."""
    times = np.asarray(times)
    _, _, period = beat_coordinates(times, points)
    bounds = np.rint((times[:, None] + period[:, None] * CONTEXT_EDGES) / 10).astype(
        np.int64
    )
    bounds = bounds.clip(0, len(mel))
    flat = np.asarray(mel, dtype=np.float32).reshape(len(mel), -1)
    cumulative = np.concatenate(
        [np.zeros((1, flat.shape[1]), dtype=np.float32), np.cumsum(flat, axis=0)],
        axis=0,
    )
    lo, hi = bounds[:, :-1], bounds[:, 1:]
    # Edge bins with no audio use the nearest frame.
    result = (cumulative[hi] - cumulative[lo]) / np.maximum(1, hi - lo)[..., None]
    empty = hi == lo
    result[empty] = flat[np.minimum(lo[empty], len(flat) - 1)]
    return result.reshape(len(times), -1).astype(np.float32)


def encode_chart(notes, points):
    """Preserve independent raw ends; targets express each hold length in beats."""
    notes = np.asarray(sorted(notes), dtype=np.int64)
    if notes.ndim != 2 or notes.shape[1] != 3 or not len(notes):
        raise ValueError("expected nonempty (start, lane, end) notes")
    times = np.unique(notes[:, 0])
    states = np.zeros((len(times), 4), dtype=np.int64)
    ends = np.full((len(times), 4), -1, dtype=np.int64)
    held = np.full(4, -1)
    for start, lane, end in notes:
        i = np.searchsorted(times, start)
        if (
            start < 0
            or lane < 0
            or lane > 3
            or states[i, lane]
            or (end != -1 and end <= start)
            or start < held[lane]
        ):
            raise ValueError("invalid, duplicate, or overlapping chart notes")
        states[i, lane] = 1 if end == -1 else 2
        ends[i, lane] = end
        held[lane] = end
    tokens = states @ (3 ** np.arange(4))
    beats, _, _ = beat_coordinates(times, points)
    end_beats, _, _ = beat_coordinates(ends.reshape(-1), points)
    durations = np.where(
        states == 2, np.maximum(0, end_beats.reshape(-1, 4) - beats[:, None]), 0
    ).astype(np.float32)
    return times, tokens, ends, durations


def hand_features(time, last_press, held_until, period):
    occupied = held_until > time
    remaining = np.maximum(0, held_until - time) / period
    age = np.maximum(0, time - last_press) / period
    return np.concatenate(
        [occupied, np.log1p(remaining).clip(0, 4), np.log1p(age).clip(0, 4)]
    ).astype(np.float32)


def reference_hands(times, tokens, ends, points):
    _, _, periods = beat_coordinates(times, points)
    last = np.full(4, -1e9)
    held = np.full(4, -1.0)
    result = []
    for i, time in enumerate(times):
        result.append(hand_features(time, last, held, periods[i]))
        active = TOKEN_STATES[tokens[i]] > 0
        last[active] = time
        held[active] = ends[i, active]
    return np.asarray(result)


def decode_chart(times, tokens, ends):
    return [
        (int(time), lane, int(ends[i, lane]) if state == 2 else -1)
        for i, time in enumerate(times)
        for lane, state in enumerate(TOKEN_STATES[tokens[i]])
        if state
    ]


def beat_to_time(beats, points):
    points = timing_array(points)
    starts = np.r_[0.0, np.cumsum(np.diff(points[:, 0]) / points[:-1, 1])]
    beats = np.asarray(beats)
    idx = np.maximum(0, np.searchsorted(starts, beats, side="right") - 1)
    return points[idx, 0] + (beats - starts[idx]) * points[idx, 1]


def snap_rhythm(times, points, tolerance=20.0):
    """Choose the simplest close straight/triplet grid; preserve off-grid notes."""
    times = np.asarray(times, dtype=np.float64)
    beats, _, _ = beat_coordinates(times, points)
    result = times.copy()
    done = np.zeros(len(times), dtype=bool)
    for division in (1, 2, 3, 4, 6, 8, 12, 16):
        candidate = beat_to_time(np.round(beats * division) / division, points)
        close = (np.abs(candidate - times) <= tolerance) & ~done
        result[close] = candidate[close]
        done |= close
    return np.unique(np.maximum(0, np.rint(result)).astype(np.int64))
