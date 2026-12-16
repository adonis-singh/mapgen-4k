"""Frame-level acoustic evidence, independent of any proposed tempo or chart."""

import numpy as np
import torch
from torch import nn
from .events_v7 import nearest
from .layers_v7 import CONTEXT
from .signal_ops import expit, find_peaks_1d as find_peaks, maximum_filter1d
from .train_layers_v7 import TemporalBlock

WIDTH = 56
LABELS = 6


def features(fast, mid, flux, piano):
    n = len(fast)
    x = np.arange(n) // 4
    bands = fast[:, :64].reshape(n, 16, 4).mean(-1, dtype=np.float32)
    parts = fast[:, 64:].astype(np.float32)
    mix = np.log1p(flux.reshape(-1)[: 2 * n].astype(np.float32).reshape(n, 2)) * 24
    prob = piano.astype(np.float32).reshape(-1, 2, 4, 22) / 255
    sustain = prob[:, 0]
    change = np.diff(sustain, axis=0, prepend=sustain[:1])
    keys = np.column_stack((sustain.max(2), prob[:, 1].max(2), change.max(2))) * 96
    spec = mid[:, :96].reshape(-1, 4, 24).astype(np.float32)
    delta = np.diff(spec, axis=0, prepend=spec[:1])
    mag = np.column_stack((np.maximum(delta, 0).mean(2), np.maximum(-delta, 0).mean(2))) * 2
    punch = np.maximum(0, np.diff(bands, axis=0, prepend=bands[:1])).reshape(n, 2, 8).max(2)
    raw = np.column_stack((bands, parts, mix, keys[x.clip(max=len(keys) - 1)], mag[x], punch))
    return np.rint(raw).clip(-127, 127).astype(np.int8)


WEIGHTS = (3.0, 10.0, 10.0, 5.0, 4.0, 3.0)


class AcousticClock(nn.Module):
    """Predict taps, holds, releases, jumps, beats and half-beats from the audio alone."""

    dilations = (1, 2, 4, 8, 16, 32, 64, 128, 256, 4, 2, 1)

    def __init__(self, width=128):
        super().__init__()
        self.input = nn.Linear(WIDTH, width)
        self.request = nn.Linear(CONTEXT, width)
        self.blocks = nn.ModuleList(TemporalBlock(width, d, dropout=0.08) for d in self.dilations)
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, LABELS))
        self.register_buffer("odds", torch.tensor(WEIGHTS), persistent=False)

    def forward(self, x, context, valid):
        data = x.float() / 24.0
        if self.training:
            keep = torch.rand(len(x), 1, 6, device=x.device)
            music = keep[:, :, 0:1] > 0.15
            stems = keep[:, :, 1:5] > 0.07
            # The pitch estimate and each instrument provide independent clues.
            data[:, :, :16] *= music
            data[:, :, 16:32] *= stems.repeat_interleave(4, -1)
            data[:, :, 32:34] *= music
            data[:, :, 34:46] *= keep[:, :, 5:] > 0.08
            data[:, :, 46:54] *= stems.repeat(1, 1, 2)
            data[:, :, 54:56] *= music
        y = self.input(data) + self.request(context)[:, None]
        mask = valid[..., None].to(y.dtype)
        for block in self.blocks:
            y = block(y, mask)
        return self.output(y).float()

    def probabilities(self, x, context, valid):
        return torch.sigmoid(self(x, context, valid) - self.odds.log())


class Accents:
    """Compare complete policy takes with predicted notes anywhere in the audio."""

    def __init__(self, probabilities, features):
        # One peak per distinct predicted note. Keep the matching windows disjoint.
        index = find_peaks(probabilities[:, 0], height=0.12, distance=8)[0]
        self.times = index * 10.0
        self.confidence = probabilities[index, 0]
        stems = features[:, 16:32].astype(np.float32).reshape(-1, 4, 4) / 24
        attack = maximum_filter1d(stems[:, :, 1], 5, axis=0)
        energy = maximum_filter1d(stems[:, :, 0], 7, axis=0)
        other = np.max(np.where(energy[:, 1:] > -1.0, attack[:, 1:], 0), 1)
        self.salience = expit(2 * (other - 1.25)) * expit(2 * (0.7 - attack[:, 0]))
        self.emphasis = self.salience[index]

    def match(self, rows, bounds):
        step = np.rint(rows / 10).astype(int).clip(0, len(self.salience) - 1)
        time_bins = np.searchsorted(bounds[1:-1], self.times, side="right")
        row_bins = np.searchsorted(bounds[1:-1], rows, side="right")
        n = len(bounds) - 1
        if not len(rows):
            return np.zeros(n), np.zeros(n)
        assigned = nearest(rows, self.times)
        matched = (np.abs(rows[assigned] - self.times) <= 35.0) & (time_bins == row_bins[assigned])

        def agreement(signals, placed, hit_weight):
            total = np.bincount(time_bins, signals, minlength=n)
            used = np.bincount(row_bins, placed, minlength=n)
            hits = np.bincount(time_bins, hit_weight * matched, minlength=n)
            return 2 * hits / np.maximum(1.0, total + used)

        normal = agreement(self.confidence, None, self.confidence)
        placed = self.salience[step]
        shared = np.minimum(self.emphasis, placed[assigned])
        musical = agreement(self.confidence * self.emphasis, placed, self.confidence * shared)
        return normal, musical

    def score(self, notes, *, press=None):
        if press is None:
            a = notes if isinstance(notes, np.ndarray) and notes.dtype == np.int32 and notes.ndim == 2 else np.asarray(notes, np.int32).reshape(-1, 3)
            times = np.unique(a[:, 0])
        else:
            times = press
        normal, musical = self.match(times, np.array([0, len(self.salience) * 10]))
        return dict(acoustic_match=float(normal[0]), responsive_accents=float(musical[0]))


@torch.no_grad()
def track(model, signal, context):
    device = model.input.weight.device
    x = torch.from_numpy(signal)[None].to(device)
    request = torch.as_tensor(context, device=device)[None]
    valid = torch.ones((1, len(signal)), dtype=torch.bool, device=device)
    chunks = []
    # Each three-tap layer reads one dilation either side of the current
    # frame. Round the total overlap up to a multiple of 16 frames.
    overlap = ((sum(model.dilations) + 15) // 16) * 16
    for i in range(0, len(signal), 8192):
        a, b = max(0, i - overlap), min(len(signal), i + 8192 + overlap)
        prob = model.probabilities(x[:, a:b], request, valid[:, a:b])
        chunks.append(prob[0, i - a : i - a + 8192].cpu().numpy())
    return Accents(np.concatenate(chunks), signal)
