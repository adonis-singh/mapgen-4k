"""Separate instruments and measure spectra at 10 and 40 ms on the GPU."""
from __future__ import annotations

from contextlib import nullcontext

import torch
from torch.nn import functional as F

from .audio_v4 import STEM_NAMES, _get_demucs, load_demucs_model
from .audio_v5 import _stems_to_feat_v5
from .semitones import _cqt_25hz_gpu


def slices(n, window, stride):
    starts = list(range(0, max(1, n - window + 1), stride))
    if starts[-1] + window < n:
        starts.append(n - window)
    return starts


def group(items, n):
    for i in range(0, len(items), n):
        yield torch.stack(items[i:i+n])


def pooled(x, steps):
    pad = steps * 4 - len(x)
    return torch.cat((x, x[-1:].expand(pad, -1))).view(steps, 4, -1).mean(1)


class SpectralFeatures:
    def __init__(self, device="cuda", chunks=2, *, preloaded_demucs=None):
        self.device = device
        self.chunks = chunks
        if preloaded_demucs is not None:
            self.demucs = load_demucs_model(device, preloaded_demucs)
        else:
            self.demucs = _get_demucs(device).models[0]
        self.order = [self.demucs.sources.index(n) for n in STEM_NAMES]
        self.seg = int(round(self.demucs.segment * self.demucs.samplerate))
        axis = torch.arange(self.seg, device=device, dtype=torch.float32)
        self.triangle = torch.minimum(axis + 1, self.seg - axis) / (self.seg // 2)

    def amp(self):
        return torch.autocast("cuda", dtype=torch.bfloat16) if str(self.device).startswith("cuda") else nullcontext()

    def separate(self, waves):
        if len(waves) == 1:
            x = waves[0]
            n = x.shape[1]
            std, mean = torch.std_mean(x.mean(0), correction=0)
            std = std + 1e-8
            starts = slices(n, self.seg, round(.88 * self.seg))
            norm = (x - mean) / std
            if norm.shape[1] < self.seg:
                norm = F.pad(norm, (0, self.seg - norm.shape[1]))
            stems = x.new_zeros(4, n)
            denom = x.new_zeros(n)
            with self.amp():
                for pos in range(0, len(starts), self.chunks):
                    batch_starts = starts[pos:pos + self.chunks]
                    batch = torch.stack([norm[:, i:i + self.seg] for i in batch_starts])
                    out = self.demucs(batch)[:, self.order].float().mean(2)
                    for i, t in zip(batch_starts, out.unbind(), strict=True):
                        k = min(n - i, self.seg)
                        stems[:, i:i + k].addcmul_(t[:, :k], self.triangle[:k])
                        denom[i:i + k].add_(self.triangle[:k])
            yield stems.div_(denom).mul_(std).add_(mean)
            return
        chunks = []
        meta = []
        for x in waves:
            std, mean = torch.std_mean(x.mean(0), correction=0)
            std = std + 1e-8
            starts = slices(x.shape[1], self.seg, round(.88 * self.seg))
            norm = (x - mean) / std
            if norm.shape[1] < self.seg:
                norm = F.pad(norm, (0, self.seg - norm.shape[1]))
            chunks.extend(norm[:, i:i+self.seg] for i in starts)
            meta.append((starts, std, mean))
        with self.amp():
            separated = [self.demucs(b)[:, self.order].float().mean(2).half()
                         for b in group(chunks, self.chunks)]
        results = iter(t for b in separated for t in b.unbind())
        for x, (starts, std, mean) in zip(waves, meta, strict=True):
            n = x.shape[1]
            stems = x.new_zeros(4, n)
            denom = x.new_zeros(n)
            for i in starts:
                k = min(n - i, self.seg)
                stems[:, i:i+k].addcmul_(next(results)[:, :k], self.triangle[:k])
                denom[i:i+k].add_(self.triangle[:k])
            yield stems.div_(denom).mul_(std).add_(mean)

    @torch.inference_mode()
    def __call__(self, stereo, *, measure_voice=False):
        waves = [torch.as_tensor(w, device=self.device, dtype=torch.float32) for w in stereo]
        mix_features = []
        for wave, stems in zip(waves, self.separate(waves), strict=True):
            if measure_voice:
                # The encoded stem dynamics are normalized independently.
                # Measure the vocal share before losing the relative levels.
                power = stems.square().sum(1)
                self.voice_share = float(power[3] / power.sum().clamp_min(1e-8))
            dense = _stems_to_feat_v5(wave.mean(0), stems, self.device, return_device=True)
            steps = (len(dense) + 3) // 4
            fast = torch.cat((dense[:, :64], dense[:, 160:176]), dim=1)
            cqts = _cqt_25hz_gpu(torch.stack((stems[3], stems[2])), steps, self.device)
            mid = torch.cat((pooled(dense[:, 64:160], steps), cqts[0], cqts[1],
                             pooled(dense[:, 176:188], steps)), dim=1)
            mix_features.append(tuple((a * 24).round_().clamp_(-127, 127).to(torch.int8) for a in (fast, mid)))
        return [(fast.cpu().numpy(), mid.cpu().numpy()) for fast, mid in mix_features]
