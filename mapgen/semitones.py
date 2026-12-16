"""Semitone energy for the isolated melodic instruments, sampled every 40 ms."""
from functools import lru_cache

import numpy as np
import torch
from torch.nn import functional as F

from . import config as C

CQT_BINS = 48


@lru_cache(maxsize=4)
def _semitone_cqt_bank(sr: int = C.SR, n_fft: int = 4096, f_min: float = 65.406391, n_bins: int = CQT_BINS) -> np.ndarray:
    """Triangular log-frequency semitone filterbank matrix [n_fft//2+1, n_bins] covering C2..B5."""
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    edges = f_min * (2.0 ** (np.arange(-1, n_bins + 1, dtype=np.float64) / 12.0))
    fb = np.zeros((len(freqs), n_bins), dtype=np.float32)
    for b in range(n_bins):
        lo, mid, hi = edges[b], edges[b + 1], edges[b + 2]
        up = (freqs - lo) / max(mid - lo, 1e-6)
        dn = (hi - freqs) / max(hi - mid, 1e-6)
        w = np.clip(np.minimum(up, dn), 0.0, 1.0)
        s = w.sum()
        if s > 1e-9:
            fb[:, b] = (w / s).astype(np.float32)
    return fb


_CQT_FB_CACHE: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}


def _cqt_25hz_gpu(mono_stem: torch.Tensor, target_t25: int, device: str) -> torch.Tensor:
    """Compute standardized [target_t25, 48] log-semitone CQT at 25 Hz (hop=1764 @ 44.1kHz) on GPU."""
    key = str(device)
    if key not in _CQT_FB_CACHE:
        _CQT_FB_CACHE[key] = (
            torch.from_numpy(_semitone_cqt_bank()).to(device),
            torch.hann_window(4096, device=device, dtype=torch.float32),
        )
    fb, win = _CQT_FB_CACHE[key]
    n_fft = 4096
    hop = C.HOP * 4  # 1764 samples = 40ms = 25 Hz
    x = mono_stem.float()
    if x.shape[-1] < n_fft:
        x = F.pad(x, (0, n_fft - x.shape[-1]))
    spec = torch.stft(x, n_fft=n_fft, hop_length=hop, win_length=n_fft, window=win, center=True, return_complex=True)
    pwr = spec.abs().pow(2).transpose(-2, -1)  # [..., T', F]
    cqt = torch.log1p(100.0 * (pwr @ fb))  # [..., T', 48]
    cqt = (cqt - cqt.mean(dim=-2, keepdim=True)) / (cqt.std(dim=-2, keepdim=True).clamp_min(1e-4))
    cqt = cqt.clamp(-5.0, 5.0)
    t_len = cqt.shape[-2]
    if t_len >= target_t25:
        return cqt[..., :target_t25, :]
    return F.pad(cqt, (0, 0, 0, target_t25 - t_len))
