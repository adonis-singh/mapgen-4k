"""Gameplay measurements for full rollouts. No event labels are consulted by the scorer."""
from __future__ import annotations

import numpy as np
from .events_v7 import FAST_REPEAT_MS, GAP, GRID_POS_WEIGHTS, nearest
from .layers_v7 import STEP, TRIPLE_METER
from .rating_v7 import rating_profile
from .signal_ops import expit, find_peaks_1d as find_peaks, maximum_filter1d, minimum_filter1d, uniform_filter1d
from .timing_v7 import TICKS


def f1(pred, ref, tolerance=35):
    a, b = np.unique(pred), np.unique(ref)
    i = j = hit = 0
    while i < len(a) and j < len(b):
        gap = int(a[i])-int(b[j])
        if abs(gap) <= tolerance:
            i += 1
            j += 1
            hit += 1
        elif gap < 0:
            i += 1
        else:
            j += 1
    return 2*hit / max(1, len(a)+len(b))


def reference_metrics(notes, reference):
    a = np.array(notes, np.int32).reshape(-1, 3)
    r = np.asarray(reference, np.int32).reshape(-1, 3)
    return dict(onset_f1=f1(a[:, 0], r[:, 0]), start_f1=f1(a[a[:,2]>0,0], r[r[:,2]>0,0]),
                release_f1=f1(a[a[:,2]>0,2], r[r[:,2]>0,2]),
                lane_f1=np.mean([f1(a[a[:,1]==l,0], r[r[:,1]==l,0]) for l in range(4)]))


class GridEvidence:
    """Match events to probabilities predicted from audio and the requested style alone."""

    def __init__(self, clock, logits):
        self.clock = clock
        # Undo the positive-class odds multiplier used in the binary grid loss.
        prob = expit(logits[:, 1:4] - np.log(np.asarray(GRID_POS_WEIGHTS[1:], np.float32)))
        self.prefix = np.vstack((np.zeros((1, 3)), np.cumsum(prob, axis=0, dtype=np.float64)))

    def match(self, times, column, window=35):
        times = np.unique(times)
        left = np.searchsorted(self.clock, times-window)
        right = np.searchsorted(self.clock, times+window, side="right")
        # Assign overlapping windows to the closer candidate. One predicted
        # event cannot reward a pair of closely spaced taps twice.
        cut = np.searchsorted(self.clock, (times[:-1]+times[1:])*.5, side="right")
        left[1:] = np.maximum(left[1:], cut)
        right[:-1] = np.minimum(right[:-1], cut)
        mass = self.prefix[:, column]
        hits = np.minimum(1., mass[right] - mass[left]).sum()
        return float(2*hits / max(1., mass[-1] + len(times)))

    def score(self, notes):
        a = notes if isinstance(notes, np.ndarray) and notes.dtype == np.int32 and notes.ndim == 2 else np.asarray(notes, np.int32).reshape(-1, 3)
        t, _, end = a.T
        held = end > t
        return dict(onset_match=self.match(t, 0), hold_match=self.match(t[held], 1),
                    release_match=self.match(end[held], 2))


def alignment_score(matches):
    return 3 * matches["onset_match"] + 4 * (matches["hold_match"] + matches["release_match"])


class LayerEvidence:
    """A second rhythm prediction conditioned on separated instruments and playing style."""

    def __init__(self, clock, features, logits, duration):
        self.time = clock[::STEP]
        self.valid = (self.time >= 0) & (self.time <= duration)
        press, hold, release, jump = expit(logits).T
        self.press = press * self.valid
        self.hold = hold * self.valid
        self.release = release * self.valid
        # A distinct change in the bass, accompaniment or vocals away from a
        # dominant drum. Require a real instrument signal as well as a flux peak.
        stems = features[:, :32].astype(np.float32).reshape(-1, 4, 8)/24
        attacks = np.where(stems[:, :, 0] > -1., stems[:, :, 2], 0.)
        other = attacks[:, 1:].max(1)
        separate = (other >= 1.5) & (attacks[:, 0] < .67)
        self.accent = self.press * separate
        # Charts often end before the recording. Keep repeated, isolated drum
        # attacks audible to the policy when that learned prior says to stop.
        strike = ((stems[:, :, 0] > -.4) & (stems[:, :, 1] > .8)
                  & (attacks > .5) & self.valid[:, None])
        repeats = np.zeros_like(attacks)
        triple = features[:, TRIPLE_METER] > 0
        for beats in (3, 4):
            use = triple == (beats == 3)
            for offset in (beats * (TICKS // STEP), 2 * beats * (TICKS // STEP)):
                same_meter = (use[:-offset] & use[offset:])[:, None]
                repeats[offset:] += strike[:-offset] & same_meter
                repeats[:-offset] += strike[offset:] & same_meter
        recurring = strike & (repeats >= 2)
        self.exposed = recurring[:, 0] & (press < .35)
        # A regular part can surface when the drums recede. A quiet echo
        # still needs a distinct attack and recurring evidence on the same stem.
        self.response = ((recurring[:, 1:] & (attacks[:, 1:] > 1.5)).any(1)
                         & (stems[:, 0, 0] < .6))
        self.expected = self.press + .55 * jump * self.valid
        # A release alone may have no press. Preserve those rows during sampling.
        self.row = np.maximum(press, release) * self.valid
        # Conditional jump log-odds and the support for an attack at this position.
        p = (jump / np.maximum(.05, press)).clip(.004, .96)
        self.jumps = np.column_stack((np.log(p / (1.-p)), (self.press/.4).clip(0, 1)))

    def guide(self, clock):
        """Logit correction on the model's existing event lattice, before decoding."""
        bias = np.zeros_like(clock)
        bias[::STEP] = (.8 * (self.row - .5) + .8 * self.accent
                        + 5. * self.exposed + 1.2 * self.response)
        return bias

    def match(self, notes, *, press_counts=None):
        if press_counts is not None:
            press, counts = press_counts
        else:
            a = notes if isinstance(notes, np.ndarray) and notes.dtype == np.int32 and notes.ndim == 2 else np.asarray(notes, np.int32).reshape(-1, 3)
            press, counts = np.unique(a[:, 0], return_counts=True)
        matched = np.zeros(len(self.time), bool)
        if len(press):
            slot = nearest(self.time, press)
            matched[slot[np.abs(self.time[slot] - press) <= 35.]] = True
        accuracy = 2. * self.press[matched].sum() / max(1., self.press.sum() + len(press))
        accents = self.accent[matched].sum() / max(1., self.accent.sum())
        # A held key does not count as a fresh onset underneath the hold.
        error = (self.press-matched) * self.valid
        missed_pulse = self.exposed & ~matched
        miss = np.maximum(0., error) * (.6 + self.accent) + missed_pulse + .45*(self.response & ~matched)
        missing = uniform_filter1d(miss.reshape(-1, 4).sum(1), 8, mode="constant")
        observed = np.r_[0., np.cumsum(1. + .55*(counts-1))]
        expected = np.r_[0., np.cumsum(self.expected)]
        edges = self.time[2::4, None] + np.array([-1500, 1500])
        load = np.diff(observed[np.searchsorted(press, edges)], axis=1).ravel()/3
        plan = np.diff(expected[np.searchsorted(self.time, edges)], axis=1).ravel()/3
        excess = np.maximum(0., load - plan - 1.5)
        shortfall = np.maximum(0., plan - load - 1.5)
        risk = missing + .42*excess + .34*shortfall
        metrics = dict(layer_match=float(accuracy), secondary_coverage=float(accents),
                       phrase_error=float((excess + shortfall).mean()), missed_phrase=float(missing.max()),
                       missed_pulses=float(missed_pulse.sum()))
        return metrics, risk


def audio_evidence(audio):
    bands = audio["fast"][:, :64].astype(np.float32)/24
    energy = uniform_filter1d(bands.mean(1), 85)
    peak = uniform_filter1d(bands.max(1), 40)
    flux = np.clip(audio["flux"].astype(np.float32).reshape(-1), 0, 20)
    attack = maximum_filter1d(flux, 9)
    attack = np.minimum(1, attack / max(1, np.percentile(attack, 85)))
    piano = audio["piano"].astype(np.float32)/255
    sustain = np.max(piano[:, :88], axis=1)
    releases = np.max(
        np.maximum(0, piano[:-2,:88] - piano[2:,:88]), axis=1)
    releases = np.pad(releases, 1)
    # A quiet solo may excite just one band. Require pitch or transient evidence as well
    # so silence and a stationary noise floor are not interpreted as an introduction.
    tonal = maximum_filter1d(sustain, 15)[np.minimum(np.arange(len(energy))//4,len(sustain)-1)]
    transients = maximum_filter1d(flux, 141)[np.minimum(np.arange(len(energy))*2,len(flux)-1)]
    broadband = energy > np.median(energy) - .70*max(.20,energy.std())
    salient = (peak > np.percentile(peak,80)-1.10) & ((tonal > .32) | (transients > 4.))
    # A fade can stay well below the chorus level. Resolve it from local spectral
    # contrast only when pitch and moving transients agree.
    quiet = (peak - energy > 1.30) & (tonal > .50) & (transients > 2.)
    active = quiet | ((broadband | salient) & ((transients > 1.5) | (tonal > .25)))
    active_total = np.r_[0, np.cumsum(active)] / 100
    accents = find_peaks(flux, height=3.0, distance=35, prominence=1.5)[0]
    hit = np.zeros(len(active),np.float32)
    hit[(accents//2).clip(max=len(hit)-1)] = 1.
    # Integrate activity rather than wall time: a silent lead-in consumes no musical time.
    attention = np.r_[0., np.cumsum(active * (.01+.155*hit))]
    return dict(attack=attack, active=active_total, attention=attention, sustain=sustain,
                releases=maximum_filter1d(releases, 3), duration=len(energy)/100)


class ArticulationEvidence:
    """Audio evidence for starts, sustained pitches and rests on a 10 ms clock."""

    def __init__(self, audio, active, grid, *, fixed_timing):
        bands = audio["fast"][:, :64].astype(np.float32) / 24
        frames = np.arange(len(bands))
        self.tick = np.rint(grid / 10).astype(int).clip(0, len(frames) - 1)
        # A gap between attacks can be a held note. Only suppress a rest
        # when the existing activity estimator is quiet on both sides.
        self.rest = ~maximum_filter1d(np.diff(active) > 0, 51)

        # Beat This! runs at 50 Hz. Smooth its peak confidence over two
        # seconds, preserving the meter across brief breaks up to 3.5 s.
        self.weak = np.zeros(len(frames), np.float32)
        if not fixed_timing:
            beats = audio["beat_prior"][:, 0].astype(np.float32)
            confidence = uniform_filter1d(maximum_filter1d(beats, 70), 100)
            local = np.interp(frames / 2, np.arange(len(beats)), confidence)
            surrounding = np.interp(frames / 2, np.arange(len(beats)), maximum_filter1d(beats, 351))
            self.weak = ((.9-local)/.5).clip(0., 1.)**2 * ((.95-surrounding)/.2).clip(0., 1.)
            self.weak = self.weak.astype(np.float32)

        # Compare adjacent spectra instead of treating loudness or a
        # locally normalized fluctuation in a fade as a new attack.
        smooth = uniform_filter1d(bands, 4, axis=0)
        rise = (smooth[(frames+2).clip(max=len(frames)-1)] - smooth[(frames-4).clip(min=0)]).clip(0).mean(1)
        peaks = find_peaks(rise, distance=9, prominence=.045)[0]
        attack = np.zeros_like(rise)
        attack[peaks] = np.clip((rise[peaks]-.07) / max(.26, np.percentile(rise, 98)-.07), 0., 1.)
        attack = maximum_filter1d(attack, 5)

        # Basic Pitch runs at 25 Hz. Follow each pitch separately for 320 ms
        # before pooling keys, so a fast run cannot look like one sustain.
        keys = audio["piano"][:, :88].astype(np.float32) / 255
        stable = minimum_filter1d(keys, 8, axis=0, origin=-4, mode="constant")
        previous = uniform_filter1d(keys, 4, axis=0, origin=1, mode="constant")
        previous = np.pad(previous, ((2, 0), (0, 0)))[:-2]
        pitch_frame = ((frames+2)//4).clip(max=len(keys)-1)
        self.sustain = ((stable.max(1)[pitch_frame]-.20)/.32).clip(0., 1.)
        onset = (stable-previous).max(1)[pitch_frame]
        lift = (maximum_filter1d(onset, 13)/.24).clip(0., 1.)
        support = np.maximum(attack, .75*lift)
        self.quiet = self.weak * (1.-3.*uniform_filter1d(attack, 90)).clip(0., 1.)
        self.unsupported = self.quiet * (1.-support)
        self.row = self.weak * (7.5*support - 2.6 - 4.2*self.sustain*(1.-support))
        self.hold = self.weak * (2.25*self.sustain + 3.1*lift - 1.6).clip(-1.6, 2.4)
        self.pitch_sum = np.vstack((np.zeros((1, 88)), np.cumsum(keys, axis=0, dtype=np.float64)))
        n = len(self.rest)
        self._rest_prefix = np.empty(n + 1, np.int64)
        self._rest_prefix[0] = 0
        np.cumsum(self.rest, out=self._rest_prefix[1:])
        self._qs_prefix = np.empty(n + 1, np.float64)
        self._qs_prefix[0] = 0.0
        np.cumsum(self.quiet * self.sustain * (~self.rest), dtype=np.float64, out=self._qs_prefix[1:])
        self._quiet_prefix = np.empty(n + 1, np.float64)
        self._quiet_prefix[0] = 0.0
        np.cumsum(self.quiet, dtype=np.float64, out=self._quiet_prefix[1:])

    def guide(self, q):
        # More difficult charts can follow subtler attacks, including those
        # under an ongoing note. Silence is independent of the requested Q.
        bias = self.row * (1.-np.clip((q-12)/24, 0., .4))
        bias[self.rest] = -12.
        return bias[self.tick].astype(np.float32), self.hold[self.tick]

    def score(self, notes):
        """Score the whole held interval, counting overlapping coverage once."""
        a = notes if isinstance(notes, np.ndarray) and notes.dtype == np.int32 and notes.ndim == 2 else np.asarray(notes, np.int32).reshape(-1, 3)
        t, _, end = a.T
        n_frames = len(self.rest)
        held = end > t
        heads = (t // 10).clip(0, n_frames - 1)
        h_heads = heads[held]
        tails = (end[held] // 10).clip(0, n_frames - 1)
        cost = 0.15 * float(self.rest[heads].sum())
        covered_sum = 0.0
        if len(h_heads):
            ev_pos = np.concatenate((h_heads, tails))
            ev_del = np.empty(len(ev_pos), np.int32)
            ev_del[: len(h_heads)] = 1
            ev_del[len(h_heads) :] = -1
            order = np.argsort(ev_pos, kind="mergesort")
            ev_pos = ev_pos[order]
            ev_del = ev_del[order]
            last_of_group = np.empty(len(ev_pos), dtype=bool)
            last_of_group[:-1] = ev_pos[:-1] != ev_pos[1:]
            last_of_group[-1] = True
            cnt = np.cumsum(ev_del)[last_of_group]
            pos = ev_pos[last_of_group]
            if len(pos) > 1:
                p0, p1, c = pos[:-1], pos[1:], cnt[:-1]
                pos_mask = c > 0
                if np.any(pos_mask):
                    pa, pb, cp = p0[pos_mask], p1[pos_mask], c[pos_mask]
                    cost += 0.025 * float(np.dot(cp, self._rest_prefix[pb] - self._rest_prefix[pa]))
                    covered_sum = float((self._qs_prefix[pb] - self._qs_prefix[pa]).sum())
                ov_mask = c > 1
                if np.any(ov_mask):
                    oa, ob, co = p0[ov_mask], p1[ov_mask], c[ov_mask] - 1
                    cost += 9.0 * float(np.dot(co, self._quiet_prefix[ob] - self._quiet_prefix[oa])) / n_frames
            ai = h_heads // 4
            bi = (tails + 3) // 4
            confidence = (self.pitch_sum[bi] - self.pitch_sum[ai]).max(axis=1) / np.maximum(1, bi - ai)
            unsupported = ((0.40 - confidence) / 0.40).clip(0.0, 1.0)
            cost += 0.012 * float(np.sum(unsupported * self.weak[h_heads] * (tails - h_heads)))
        cost += 5.0 * float(self.unsupported[heads].sum()) / (n_frames / 100)
        return float(16.0 * (covered_sum / n_frames) - cost)


def coverage_deadlines(grid, audio):
    evidence = audio_evidence(audio)
    clock = evidence["attention"]
    at = clock[np.rint(grid/10).astype(np.int32).clip(0, len(clock)-1)]
    return (np.searchsorted(at, at+2.35, side="right")-1).astype(np.int32)


def _windows(t, window):
    return np.searchsorted(t, t+window) - np.arange(len(t))


def _holes(t, end, evidence):
    start = np.r_[0, np.maximum.accumulate(np.maximum(t, end))]
    stop = np.r_[t, len(evidence["active"])*10-10]
    width = np.maximum(0, stop-start)/1000.
    prefix = evidence["active"]
    active = np.maximum(0, prefix[(stop//10).clip(0, len(prefix)-1)] - prefix[(start//10).clip(0, len(prefix)-1)])
    # Lead-ins and tails matter only while the music is active.
    holes = active * ((width >= 3.5) & (active > .55*width))
    attacks = np.r_[0,t].clip(0,(len(prefix)-1)*10)
    active_gap = np.diff(prefix[attacks//10])
    return dict(hole_count=int((holes>0).sum()), hole_seconds=float(holes.sum()),
                first_note_ms=int(t[0]) if len(t) else -1,
                max_active_head_gap=float(active_gap.max(initial=0)), worst_hole=float(holes.max(initial=0)))


def rhythm_stats(press, all_times, grid, *, divisions=None):
    """Distinguish common straight and triplet subdivisions from scattered fine-grid hits."""
    if divisions is None:
        divisions = np.union1d(grid[::TICKS//8], grid[::TICKS//12])
    slot = np.searchsorted(divisions, press)
    distance = np.minimum(np.abs(press - divisions[(slot-1).clip(min=0)]),
                          np.abs(press - divisions[slot.clip(max=len(divisions)-1)]))
    intervals = np.diff(press)
    changes = np.abs(np.diff(np.log(intervals))) > 1.
    # Count distinct rows so a jump doesn't become a pair of impossibly fast taps.
    quick = intervals < 130
    bounds = np.flatnonzero(np.diff(np.r_[False, quick, False]))
    runs = bounds[1::2] - bounds[::2]
    return dict(uncommon_snap=(distance > 5.).sum() / max(1, len(press)),
                pace_changes=changes.sum() / max(1, len(changes)),
                rapid_fraction=quick.sum()/max(1, len(quick)),
                rapid_run=runs.max(initial=0),
                tight_rows=(np.diff(all_times) < 55).sum() / max(1, len(all_times)-1))


def phrase_pressure(press, counts, centres, active):
    """Compare adjacent three-second passages, counting chords and fast transitions.

    A rest before the music starts isn't a sudden change in workload. Require
    audible music on both sides and use real time across tempo changes.
    """
    times = centres[:, None] + np.array([-3000, 0, 3000])
    live = np.diff(active[(times // 10).astype(int).clip(0, len(active)-1)], axis=1)
    rapid = np.diff(press, prepend=-1000) < 130
    effort = 1. + .55*(counts-1) + .55*rapid
    total = np.r_[0., np.cumsum(effort)]
    left, right = np.diff(total[np.searchsorted(press, times)], axis=1).T / 3.
    # A slow phrase turning into a moderate one is fine. Give extra weight to
    # fast passages preceded by a much easier phrase.
    rise = np.minimum(right - left, right - 5)
    return np.where(live.min(1) >= 1.8, np.maximum(0., rise), 0.)


def measure(notes, evidence, grid, *, profile=False, divisions=None, press_info=None):
    a = notes if isinstance(notes, np.ndarray) and notes.dtype == np.int32 and notes.ndim == 2 else np.asarray(notes, np.int32).reshape(-1, 3)
    t, lanes, tail = a.T
    duration = evidence["duration"]
    overall, window_start, windows = rating_profile(a)
    if press_info is not None:
        press, groups, counts = press_info
    else:
        press, groups, counts = np.unique(t, return_inverse=True, return_counts=True)
    hold = tail > t
    n = max(1, len(t))
    rows = max(1, len(press))
    release = tail[hold]
    active_span = max(1, (max(t[-1], tail.max())-t[0])/1000.) if len(t) else 1
    nps = len(t)/active_span
    release_gap = []
    jacks = fast_jacks = finger_chains = invalid = 0
    for lane in range(4):
        times = t[lanes==lane]
        ends = tail[lanes==lane]
        gaps = times[1:] - ends[:-1]
        release_gap.extend(gaps[ends[:-1] > 0].tolist())
        spacing = np.diff(times)
        jacks += int((spacing < 180).sum())
        fast_jacks += int((spacing < FAST_REPEAT_MS).sum())
        finger_chains += int(((times[2:] - times[:-2]) < 420).sum())
        invalid += int((spacing <= 0).sum() + (gaps[ends[:-1]>0] < GAP).sum())
    min_gap = min(release_gap, default=-1)
    all_times = np.union1d(press, release)
    close_rows = int((np.diff(all_times) < 24).sum())
    at = lambda ts, x, stride: x[np.clip(ts//stride, 0, len(x)-1)]
    attack = at(press, evidence["attack"], 5).sum()/rows
    chord = counts >= 2
    chord_salience = at(press[chord], evidence["attack"], 5).sum()/max(1, int(chord.sum()))
    sustain = at((t[hold]+release)//2, evidence["sustain"], 40).sum()/max(1,len(release))
    rel = at(release, evidence["releases"], 40).sum()/max(1,len(release))
    mask = np.zeros(rows, np.int32)
    np.bitwise_or.at(mask, groups, 1 << lanes)
    repeat = (mask[1:] == mask[:-1]).sum()/rows
    # Three presses with one finger can be exhausting even when each individual
    # interval is legal. Also count runs of four rows confined to one hand.
    hand = np.where(mask <= 3, 1, np.where((mask & 3) == 0, 2, 0))
    runs = ((hand[:-3] & hand[1:-2] & hand[2:-1] & hand[3:]) != 0)
    single_hand = int((runs & (press[3:] - press[:-3] < 650)).sum())
    pressure = phrase_pressure(press, counts, grid[TICKS//2::TICKS], evidence["active"])
    full = windows[windows > 0]
    peak = float(windows.max(initial=0))
    # Windows are 15 s long. Only starts in the final 15 s of the start-time
    # axis give passages contained entirely in the final 30 s of the chart.
    ending = windows[window_start >= window_start[-1] - 15_000]
    p90 = float(np.percentile(full,90)) if len(full) else 0.
    tail_risk = float(full[full>=p90].mean()) if len(full) else 0.
    imbalance = abs((lanes<2).sum()/n - .5)
    result = dict(rating=overall, notes=len(t), nps=nps, holds=len(release)/n,
                  chord_rate=chord.sum()/rows, max_chord=counts.max(initial=0), triples=int((counts>=3).sum()),
                  min_gap=min_gap, close_rows=close_rows, illegal=invalid,
                  finger_chains=finger_chains, single_hand_runs=single_hand,
                  sharpest_rise=pressure.max(initial=0.),
                  jacks=jacks/n, fast_jacks=fast_jacks/n, repeat=repeat, imbalance=imbalance, attack=attack,
                  chord_salience=chord_salience, sustain=sustain, release=rel,
                  peak=peak, p90=p90, top_decile=tail_risk, peak_at=window_start[windows.argmax()]/1000.,
                  last30s_peak=ending.max(), final15s=windows[-1],
                  burst=float(_windows(t,1000).max(initial=0)),
                  burst3=float(_windows(t,3000).max(initial=0))/3,
                  burst_hand=max(float(_windows(t[(lanes//2)==hand],1000).max(initial=0))
                                 for hand in range(2)),
                  coverage=min(1.,active_span/duration),
                  **rhythm_stats(press, all_times, grid, divisions=divisions),
                  **_holes(t, tail, evidence))
    result = {k:float(v) for k,v in result.items()}
    if profile:
        return result, window_start, windows
    return result


def gameplay_score(m, q, *, comfortable=False):
    """Reward musicality and recoverable peaks without assuming every human peak is Q+2.5."""
    q = float(q)
    if m["illegal"] or m["notes"] < 8:
        return -20.
    peak_margin = (.22*q + 1.) if comfortable else (.30*q + 1.5)
    p90_margin = (.12*q + .5) if comfortable else (.17*q + .75)
    penalty = .37*abs(m["rating"]-q) + .11*max(0,m["peak"]-q-peak_margin)
    penalty += .15*max(0,m["p90"]-q-p90_margin)
    penalty += .09*max(0, m["burst3"] - (.53*q + 4.))
    penalty += .08*max(0, m["burst_hand"] - (.30*q + 3.7))
    penalty += .8*max(0,m["max_active_head_gap"]-2.5)
    penalty += .22*m["hole_count"] + .08*m["hole_seconds"] + .10*m["worst_hole"]
    penalty += 2.8*m["imbalance"] + 1.3*m["repeat"] + .25*m["close_rows"]
    penalty += 1.6*max(0, m["jacks"] - (.055+.004*q))
    if comfortable:
        # Isolated grace notes are different from switching to double time.
        # Measure short runs as well as chart averages and 15-second QSS peaks.
        scale = np.clip((19-q)/5, 0., 1.)
        penalty += scale * (.21 * max(0., m["rapid_run"]-2) + 2.5 * m["rapid_fraction"])
        penalty += scale * (.19*np.sqrt(m["finger_chains"]) + .07*np.sqrt(m["single_hand_runs"]))
        if m["min_gap"] >= 0:
            penalty += scale * .012 * max(0., 120-m["min_gap"])
        penalty += scale * (.14 * max(0., m["sharpest_rise"]-2.0))
        penalty += scale * (18.*m["finger_chains"] + 9.*m["single_hand_runs"])/m["notes"]
        # Soft costs above the 90th percentiles of 353 ranked Q10.5–13.5 training charts.
        # Ordinary dotted and triplet passages stay on the common grid.
        penalty += 10*max(0., m["uncommon_snap"]-.006) + 7*max(0., m["fast_jacks"]-.0075)
        penalty += 3*max(0., m["tight_rows"]-.03) + 1.5*max(0., m["pace_changes"]-.115)
        penalty += .18*max(0.,m["peak"]-q-2.75)**1.35 + .25*max(0.,m["top_decile"]-q-1.6)
        penalty += .55*max(0., m["nps"] - 7., 5.-m["nps"]) + .5*m["triples"]
    return float(1.7*m["attack"] + .45*m["chord_salience"] + .3*m["sustain"] +
                 .45*m["release"] + .8*m["coverage"] - penalty)
