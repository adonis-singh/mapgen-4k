"""Chart <-> event-token conversion.

An event is a timestamp where at least one lane has a tap or LN start.
Joint token encodes all 4 lanes in base 3: 0 empty, 1 tap, 2 ln_start.
Each event carries one LN duration bucket (-1 when the event has no LN).
"""

import numpy as np

from .config import DT_BUCKETS, DT_MIN_MS, DT_MAX_MS

LANE_VOCAB = 3
N_TOKENS = LANE_VOCAB**4  # 81; token 0 (all empty) never appears in data

DUR_BUCKETS = 32
DUR_MIN_MS = 30.0
DUR_MAX_MS = 5000.0


def _log_bucket(x_ms: np.ndarray, lo: float, hi: float, n: int) -> np.ndarray:
    x = np.clip(x_ms, lo, hi)
    return np.minimum(
        (np.log(x / lo) / np.log(hi / lo) * n).astype(np.int64), n - 1
    )


def dt_bucket(dt_ms: np.ndarray) -> np.ndarray:
    return _log_bucket(dt_ms, DT_MIN_MS, DT_MAX_MS, DT_BUCKETS)


def dur_bucket(d_ms: np.ndarray) -> np.ndarray:
    return _log_bucket(d_ms, DUR_MIN_MS, DUR_MAX_MS, DUR_BUCKETS)


def dur_bucket_to_ms(b: np.ndarray) -> np.ndarray:
    frac = (b + 0.5) / DUR_BUCKETS
    return DUR_MIN_MS * (DUR_MAX_MS / DUR_MIN_MS) ** frac


def encode(notes: list[tuple[int, int, int]]):
    """notes: (start_ms, lane, end_ms or -1) -> (times_ms, tokens, durs)."""
    by_time: dict[int, list[tuple[int, int]]] = {}
    seen = set()
    for t, lane, end in notes:
        if t < 0 or not 0 <= lane < 4 or (end != -1 and end <= t):
            raise ValueError(f"invalid note: {(t, lane, end)}")
        if (t, lane) in seen:
            raise ValueError(f"duplicate note at {t} in lane {lane}")
        seen.add((t, lane))
        by_time.setdefault(t, []).append((lane, end))
    times = np.array(sorted(by_time), dtype=np.int64)
    tokens = np.zeros(len(times), dtype=np.int64)
    durs = np.full(len(times), -1, dtype=np.int64)
    for i, t in enumerate(times):
        tok = 0
        ln_lens = []
        for lane, end in by_time[t]:
            state = 1 if end < 0 else 2
            tok += state * (LANE_VOCAB**lane)
            if end >= 0:
                ln_lens.append(end - t)
        tokens[i] = tok
        if ln_lens:
            durs[i] = dur_bucket(np.array([max(ln_lens)], dtype=np.float64))[0]
    return times, tokens, durs


def decode(times_ms: np.ndarray, tokens: np.ndarray, durs: np.ndarray):
    """-> notes (start_ms, lane, end_ms or -1)."""
    notes = []
    for t, tok, d in zip(times_ms, tokens, durs):
        for lane in range(4):
            state = (tok // (LANE_VOCAB**lane)) % LANE_VOCAB
            if state == 1:
                notes.append((int(t), lane, -1))
            elif state == 2:
                end = int(t + dur_bucket_to_ms(np.array([d]))[0])
                notes.append((int(t), lane, end))
    return sorted(notes)


def token_lanes(tok: int) -> list[int]:
    return [(tok // (LANE_VOCAB**lane)) % LANE_VOCAB for lane in range(4)]
