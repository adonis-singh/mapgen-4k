"""Audio-only tempo, beat phase and meter. Authored grids are used only for labels and scoring."""
from __future__ import annotations

import numpy as np
from .rhythm import timing_array
from .signal_ops import find_peaks_1d as find_peaks, gaussian_filter1d, savgol_linear, uniform_filter1d

TICKS = 48


def musical_timing(timing):
    """Fold extreme editor BPMs by octaves into the playable pulse range."""
    p = timing_array(timing).copy()
    bpm = 60000 / p[:, 1]
    octaves = np.maximum(0, np.ceil(np.log2(bpm / 300))) - np.maximum(0, np.ceil(np.log2(60 / bpm)))
    p[:, 1] *= np.exp2(octaves)
    return p


def clock_grid(timing, duration_ms):
    p = musical_timing(timing)
    starts = np.r_[0., np.cumsum(np.diff(p[:, 0]) / p[:-1, 1])]

    def at(t):
        k = max(0, np.searchsorted(p[:, 0], t, side="right") - 1)
        return starts[k] + (t - p[k, 0]) / p[k, 1]
    start, stop = int(np.floor(at(0))), int(np.ceil(at(duration_ms)))
    b = np.arange(start * TICKS, stop * TICKS, dtype=np.float64) / TICKS
    seg = np.searchsorted(starts, b, side="right").clip(1) - 1
    t = p[seg, 0] + (b - starts[seg]) * p[seg, 1]
    bar = ((b - starts[seg]) / p[seg, 2]) % 1
    pulse = np.stack((np.sin(2*np.pi*bar), np.cos(2*np.pi*bar),
                      np.log2(400 / p[seg, 1]), (p[seg, 2] == 3)), axis=-1)[::TICKS]
    return t.astype(np.float32), pulse.astype(np.float32)


def timing_labels(n_frames, timing):
    p = musical_timing(timing)
    t = np.arange(n_frames) * 10.
    k = np.searchsorted(p[:, 0], t, side="right").clip(1) - 1
    phase = (t - p[k, 0]) / p[k, 1]

    def clicks(interval, sigma):
        dist = (phase - np.round(phase / interval) * interval) * p[k, 1]
        return np.exp(-.5 * (dist / sigma)**2)

    log_tempo = np.log2(400 / p[k, 1])
    variation = np.percentile(log_tempo, 95) - np.percentile(log_tempo, 5)
    return np.stack((clicks(1, 17), clicks(p[k, 2], 22), clicks(.5, 14), log_tempo,
                     p[k, 2] == 3, np.full(n_frames, variation > .025)), axis=-1).astype(np.float32)


def tempo_candidates(flux, count=6):
    """Find narrow spectral lines before resolving half/double-tempo ambiguities."""
    x = np.asarray(flux, np.float32)
    if len(x) < 400 or np.ptp(x) < 1e-5:
        raise ValueError("No rhythmic signal")
    import torch
    n_fft = max(2**20, 1 << (len(x) - 1).bit_length())
    spectrum = torch.fft.rfft(torch.from_numpy(x - x.mean()), n=n_fft).abs().numpy()
    grid = np.arange(75000, 240001, dtype=np.float64) / 1000
    scores = np.zeros_like(grid)
    for mult, weight in ((1, 1.), (2, .8), (4, .55), (8, .28)):
        f = grid * (mult * n_fft / 12000)
        lo = f.astype(np.int32)
        scores += weight * (spectrum[lo] + (f - lo) * (spectrum[lo+1] - spectrum[lo]))
    choices = []
    for _ in range(count):
        k = scores.argmax()
        choices.append((float(grid[k]), float(scores[k])))
        scores[max(0, k-3000):k+3001] = -1
    return choices


def phase_fit(times, strength, period, sigma):
    phase = np.rint(times % period / period * 1024).astype(np.int32) % 1024
    weights = np.maximum(0., strength - np.mean(strength))
    prof = gaussian_filter1d(np.bincount(phase, weights, minlength=1024),
                             sigma * 1024 / period, mode="wrap")
    offset = prof.argmax() * period / 1024
    error = (times - offset + .5 * period) % period - .5 * period
    kernel = np.exp(-.5 * (error / sigma)**2)
    alignment = (kernel * weights).sum() / (weights.sum() + 1e-8)
    return offset, alignment, prof / max(1e-8, prof.max())


def variable_grid(beat, down, local_log_tempo, meter):
    """Max-score path through beat peaks with local tempo and transition costs."""
    act = gaussian_filter1d(beat, 1)
    peaks = find_peaks(act, distance=9)[0]
    if len(peaks) < 3:
        raise ValueError("Insufficient beat evidence for a tempo path")
    base = 40 * np.exp2(-uniform_filter1d(local_log_tempo, 301)[peaks])
    score = np.full(len(peaks), -np.inf)
    prev = np.full(len(peaks), -1, dtype=int)
    period = base.copy()
    for i, t in enumerate(peaks):
        js = np.arange(np.searchsorted(peaks, t - 104), np.searchsorted(peaks, t - 19))
        obs = np.log1p(8 * act[t]) - .6
        if not len(js):
            score[i] = obs
            continue
        dt = t - peaks[js]
        penalty = 5 * np.log(dt / base[i])**2 + np.minimum(2., 35 * np.log(dt / period[js])**2)
        vals = score[js] - penalty
        k = int(vals.argmax())
        score[i] = vals[k] + obs
        prev[i] = js[k]
        period[i] = dt[k]
    k = int(np.argmax(score))
    chain = []
    while k >= 0:
        chain.append(peaks[k])
        k = prev[k]
    ts = np.array(chain[::-1], float)
    if len(ts) < 3:
        raise ValueError("Disconnected tempo path")
    bar0 = max(range(meter), key=lambda i: down[ts[i::meter].astype(int)].sum())
    # Local linear smoothing removes frame jitter without bending constant-tempo runs.
    ts = savgol_linear(ts, min(9, len(ts) - (len(ts)+1)%2))
    # Simplify the time-vs-beat curve after smoothing.
    boundaries = {0, len(ts)-1}
    work = [(0, len(ts)-1)]
    while work:
        a, b = work.pop()
        if b - a <= 3:
            continue
        dist = np.abs(ts[a:b+1] - np.linspace(ts[a], ts[b], b-a+1))
        k = int(dist.argmax()) + a
        if dist.max() > 2.:
            boundaries.add(k)
            work.extend([(a, k), (k, b)])
    bounds = np.array(sorted(boundaries))
    points = np.column_stack((ts[bounds[:-1]] * 10, np.diff(ts[bounds]) * 10 / np.diff(bounds),
                              np.full(len(bounds)-1, meter)))
    points[0, 0] -= ((meter - bar0) % meter) * points[0, 1]
    return points


def phase_stability(prior, period):
    """Compare global phase locking with eight-beat windows. Half-time counts as stable."""
    peaks = find_peaks(prior, height=.20, distance=10, prominence=.05)[0]
    time = peaks * 20.
    mass = prior[peaks].astype(np.float64)**2
    phases = mass * np.exp(4j*np.pi*time/period) / max(1e-8, mass.sum())
    lock = abs(phases.sum())
    window = (time / (8*period)).astype(int)
    local = np.hypot(np.bincount(window, phases.real), np.bincount(window, phases.imag))
    gain = local.sum() - lock
    # A clean change between two steady tempos can cancel phase inside a window.
    # Require long, low-jitter runs at both the original and the new tempo.
    strong = time[prior[peaks] >= .45]
    if len(strong) >= 24:
        runs = np.lib.stride_tricks.sliding_window_view(strong, 12)
        x = np.arange(12) - 5.5
        slope = (runs @ x) / (x @ x)
        steady = (runs - slope[:, None]*x).std(1) < 16.
        ratio = np.log2(slope/period)
        error = np.abs(ratio-np.round(ratio))
        # A change in the pulse tracker between straight and dotted beats (3:2)
        # has the same octave-folded distance as 4:3 and needs no tempo point.
        moved = (error > .02) & (np.abs(error - np.log2(4/3)) > .025)
        support = min((steady & (error < .015)).mean(), (steady & moved).mean())
        gain += 2 * support
    return float(lock), float(gain)


def infer_timing(flux, prediction, beat_prior):
    """prediction columns are beat, downbeat, half-beat, log2 tempo, ternary meter, tempo change."""
    beat, down, _, tempo, triple, variable = np.asarray(prediction, np.float64).T
    t = np.arange(len(beat)) * 10.
    cand = tempo_candidates(flux)
    frame_t = np.arange(len(beat_prior)) * 20.
    pulse = beat_prior[:, 0].astype(float)
    meter = 3 if triple.mean() > .5 else 4
    scores = []
    for bpm, spectral in cand:
        per = 60000 / bpm
        _, align, p_beat = phase_fit(t, beat, per, 18)
        _, _, p_flux = phase_fit(np.arange(len(flux)) * 5., flux.astype(float), per, 11)
        _, _, p_down = phase_fit(t, down, per, 23)
        phase = np.argmax(.73 * p_beat + .27 * p_flux + .20 * p_down) * per / 1024
        prior = np.exp(-.5 * ((np.median(tempo) - np.log2(bpm / 150)) / .27)**2)
        coarse, agreement, _ = phase_fit(frame_t, pulse, per, 17)
        score = spectral / cand[0][1] + .42 * align + .32 * prior + .9 * agreement
        scores.append((score, per, phase, align, coarse))
    _, per, phase, align, coarse = max(scores)
    # The pretrained beat evidence resolves half-beat ambiguities. Keep the high-resolution
    # period and the fine attack phase learned by the chart clock. The frame model's median
    # lag relative to that clock on the phase calibration corpus is about 12 ms.
    diff = (coarse - 12. - phase + per/2) % per - per/2
    half = np.rint(2*diff/per) * per/2
    phase = (phase + half + .15*(diff-half)) % per
    down = .72 * down + .28 * np.interp(t + 12.,frame_t,beat_prior[:,1].astype(float))
    shift = max(range(meter), key=lambda j: np.interp(
        np.arange(phase + per*j, t[-1], meter*per), t, down).sum())
    offset = phase + shift * per
    lock, gain = phase_stability(pulse, per)
    if variable.mean() + gain > align + .30 * lock:
        moving = .65 * beat + .35 * np.interp(t + 12., frame_t, pulse)
        p = variable_grid(moving, down, tempo, meter)
    else:
        p = np.array([[offset, per, meter]])
    return p, dict(bpm=60000 / per, phase_ms=phase, alignment=align, change=float(variable.mean()),
                   phase_lock=lock, local_gain=gain, meter=meter, segments=len(p))


def timing_errors(predicted, reference, duration_ms):
    p = musical_timing(predicted)
    ref = musical_timing(reference)
    t, _ = clock_grid(ref, duration_ms)
    ts = t[::TICKS]
    ts = ts[(ts >= 0) & (ts < duration_ms)]
    k = np.searchsorted(p[:, 0], ts, side="right").clip(1) - 1
    j = np.searchsorted(ref[:, 0], ts, side="right").clip(1) - 1
    ratio = p[k, 1] / ref[j, 1]
    scale = np.exp2(np.rint(np.log2(ratio)))
    per = p[k, 1] / np.maximum(1, scale)
    err = np.abs((ts - p[k, 0] + .5 * per) % per - .5 * per)
    drift = np.abs(ratio / scale - 1) * 120000
    return dict(phase_ms=float(np.median(err)), p90_phase_ms=float(np.percentile(err, 90)),
                drift_ms_120s=float(np.median(drift)), within_20ms=float((err <= 20).mean()),
                octave_correct=float((scale == 1).mean()), variable=len(p)>1)
