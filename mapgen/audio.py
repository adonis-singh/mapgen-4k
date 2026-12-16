"""Audio loading, multi-resolution log-mel, 12-bin harmonic chroma, and 4-band energy."""

import numpy as np
import soundfile as sf
import soxr
import torch

from .config import SR, HOP, N_MELS, N_FFTS, FMIN, FMAX

N_CHROMA = 12
N_ENERGY_BANDS = 4
ENERGY_EDGES_HZ = (27.5, 120.0, 500.0, 2500.0, 16000.0)


def load_audio(path) -> np.ndarray:
    """Load any audio file as mono float32 at SR."""
    x, sr = sf.read(
        path if hasattr(path, "read") else str(path), dtype="float32", always_2d=True
    )
    x = x.mean(axis=1)
    if sr != SR:
        x = soxr.resample(x, sr, SR)
    return np.ascontiguousarray(x)


def _hz_to_mel(f):
    return 2595.0 * np.log10(1.0 + f / 700.0)


def _mel_to_hz(m):
    return 700.0 * (10.0 ** (m / 2595.0) - 1.0)


def _mel_filterbank(n_fft: int) -> torch.Tensor:
    n_bins = n_fft // 2 + 1
    fft_freqs = np.linspace(0, SR / 2, n_bins)
    mel_pts = _mel_to_hz(np.linspace(_hz_to_mel(FMIN), _hz_to_mel(FMAX), N_MELS + 2))
    fb = np.zeros((N_MELS, n_bins), dtype=np.float32)
    for i in range(N_MELS):
        lo, mid, hi = mel_pts[i], mel_pts[i + 1], mel_pts[i + 2]
        fb[i] = np.clip(
            np.minimum((fft_freqs - lo) / (mid - lo), (hi - fft_freqs) / (hi - mid)),
            0.0,
            None,
        )
    return torch.from_numpy(fb)


def _chroma_filterbank(n_fft: int) -> torch.Tensor:
    """12-bin pitch-class filterbank over C2..C8 (65.4 Hz .. 4186 Hz) using Gaussian semitone weights."""
    n_bins = n_fft // 2 + 1
    freqs = np.linspace(0, SR / 2, n_bins)
    fb = np.zeros((N_CHROMA, n_bins), dtype=np.float32)
    valid = (freqs >= 60.0) & (freqs <= 4500.0)
    # MIDI note number: A4 (440 Hz) = 69, C = 0 mod 12
    midi = np.zeros_like(freqs)
    midi[valid] = 69.0 + 12.0 * np.log2(freqs[valid] / 440.0)
    # Gentle octave window favoring main melodic range (C3..C7)
    octave_w = np.exp(-0.5 * ((midi - 66.0) / 18.0) ** 2) * valid
    pc = midi % 12.0
    for c in range(N_CHROMA):
        dist = np.abs(((pc - c + 6.0) % 12.0) - 6.0)
        w = np.exp(-0.5 * (dist / 0.45) ** 2) * octave_w
        fb[c] = w / (w.sum() + 1e-8)
    return torch.from_numpy(fb)


def _energy_filterbank(n_fft: int) -> torch.Tensor:
    n_bins = n_fft // 2 + 1
    freqs = np.linspace(0, SR / 2, n_bins)
    fb = np.zeros((N_ENERGY_BANDS, n_bins), dtype=np.float32)
    for i in range(N_ENERGY_BANDS):
        lo, hi = ENERGY_EDGES_HZ[i], ENERGY_EDGES_HZ[i + 1]
        mask = (freqs >= lo) & (freqs < hi)
        if mask.any():
            fb[i, mask] = 1.0 / mask.sum()
    return torch.from_numpy(fb)


_FBS: dict[int, torch.Tensor] = {}
_WINDOWS: dict[int, torch.Tensor] = {}
_CHROMA_FB: dict[int, torch.Tensor] = {}
_ENERGY_FB: dict[int, torch.Tensor] = {}


def extract_features(
    x: np.ndarray, device: str = "cpu"
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract multi-res log-mel [T, 80, 3], 12-bin chroma [T, 12], and 4-band log-energy [T, 4] (all float16)."""
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all():
        raise ValueError("audio must be a nonempty, finite mono waveform")
    wav = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).to(device)
    n_frames = len(x) // HOP + 1
    mel_out = torch.empty(n_frames, N_MELS, len(N_FFTS), device=device)
    chroma_out = torch.empty(n_frames, N_CHROMA, device=device)
    energy_out = torch.empty(n_frames, N_ENERGY_BANDS, device=device)
    hi_fft = max(N_FFTS)

    for i, n_fft in enumerate(N_FFTS):
        if n_fft not in _FBS:
            _FBS[n_fft] = _mel_filterbank(n_fft)
            _WINDOWS[n_fft] = torch.hann_window(n_fft)
        fb = _FBS[n_fft].to(device)
        win = _WINDOWS[n_fft].to(device)
        is_hi = n_fft == hi_fft
        if is_hi:
            if n_fft not in _CHROMA_FB:
                _CHROMA_FB[n_fft] = _chroma_filterbank(n_fft)
                _ENERGY_FB[n_fft] = _energy_filterbank(n_fft)
            cfb = _CHROMA_FB[n_fft].to(device)
            efb = _ENERGY_FB[n_fft].to(device)

        padding = n_fft // 2
        mode = "constant" if len(x) <= padding else "reflect"
        padded = torch.nn.functional.pad(
            wav.view(1, 1, -1), (padding, padding), mode=mode
        ).flatten()
        for first in range(0, n_frames, 2000):
            count = min(2000, n_frames - first)
            segment = padded[first * HOP : (first + count - 1) * HOP + n_fft]
            spec = torch.stft(
                segment,
                n_fft,
                hop_length=HOP,
                window=win,
                center=False,
                return_complex=True,
            )
            power = spec.abs().square()
            mel = fb @ power
            mel_out[first : first + count, :, i] = torch.log(mel + 1e-5).T
            if is_hi:
                ch = torch.log1p(100.0 * (cfb @ power)).T
                ch = ch / (ch.norm(dim=-1, keepdim=True) + 1e-5)
                chroma_out[first : first + count] = ch
                en = torch.log(efb @ power + 1e-6).T
                energy_out[first : first + count] = en

    mel_out = (mel_out - mel_out.mean()) / (mel_out.std(unbiased=False) + 1e-5)
    energy_out = (energy_out - energy_out.mean(dim=0, keepdim=True)) / (
        energy_out.std(dim=0, keepdim=True, unbiased=False) + 1e-5
    )
    return (
        mel_out.half().cpu().numpy(),
        chroma_out.half().cpu().numpy(),
        energy_out.half().cpu().numpy(),
    )


def melspec(x: np.ndarray, device: str = "cpu") -> np.ndarray:
    """Multi-resolution log-mel [T, N_MELS, len(N_FFTS)] float16, standardized."""
    return extract_features(x, device)[0]
