"""V4 audio pipeline: Demucs 4-stem separation (drums/bass/other/vocals), per-stem mels, riser slopes, and drum-free chroma."""

import numpy as np
import soundfile as sf
import soxr
import torch
from torch.nn import functional as F

from .audio import _chroma_filterbank, _mel_filterbank, extract_features
from .config import FMAX, FMIN, HOP, N_FFTS, N_MELS, SR

STEM_NAMES = ("drums", "bass", "other", "vocals")
N_STEMS = 4
STEM_MELS = 24
STEM_DYN_DIM = 4  # [log_energy, flux, 2s_riser_slope, spectral_centroid]

_DEMUCS_MODEL = None
_STEM_FB: dict[int, torch.Tensor] = {}
_STEM_WIN: dict[int, torch.Tensor] = {}
_HARM_CHROMA_FB: dict[int, torch.Tensor] = {}


def load_audio_stereo(path) -> np.ndarray:
    """Load any audio file as stereo float32 [2, samples] at SR (44100 Hz)."""
    x, sr = sf.read(
        path if hasattr(path, "read") else str(path), dtype="float32", always_2d=True
    )
    if x.shape[1] == 1:
        x = np.repeat(x, 2, axis=1)
    else:
        x = x[:, :2]
    if sr != SR:
        x = soxr.resample(x, sr, SR)
    return np.ascontiguousarray(x.T, dtype=np.float32)


def _get_demucs(device: str):
    global _DEMUCS_MODEL
    if _DEMUCS_MODEL is None:
        from demucs.pretrained import get_model

        _DEMUCS_MODEL = get_model("htdemucs").eval()
    return _DEMUCS_MODEL.to(device)


def release_demucs():
    global _DEMUCS_MODEL
    _DEMUCS_MODEL = None


def _stem_mel_fb(n_fft: int = 2048) -> torch.Tensor:
    if n_fft not in _STEM_FB:
        n_bins = n_fft // 2 + 1
        freqs = np.linspace(0, SR / 2, n_bins)
        mel_lo = 2595.0 * np.log10(1.0 + FMIN / 700.0)
        mel_hi = 2595.0 * np.log10(1.0 + FMAX / 700.0)
        pts = 700.0 * (10.0 ** (np.linspace(mel_lo, mel_hi, STEM_MELS + 2) / 2595.0) - 1.0)
        fb = np.zeros((STEM_MELS, n_bins), dtype=np.float32)
        for i in range(STEM_MELS):
            lo, mid, hi = pts[i], pts[i + 1], pts[i + 2]
            fb[i] = np.clip(
                np.minimum((freqs - lo) / (mid - lo), (hi - freqs) / (hi - mid)), 0.0, None
            )
        _STEM_FB[n_fft] = torch.from_numpy(fb)
        _STEM_WIN[n_fft] = torch.hann_window(n_fft)
    return _STEM_FB[n_fft], _STEM_WIN[n_fft]


def _stft_power(mono_t: torch.Tensor, n_fft: int, win: torch.Tensor, n_frames: int) -> torch.Tensor:
    pad = n_fft // 2
    mode = "constant" if mono_t.numel() <= pad else "reflect"
    padded = F.pad(mono_t.view(1, 1, -1), (pad, pad), mode=mode).flatten()
    n_bins = n_fft // 2 + 1
    out = torch.empty(n_frames, n_bins, device=mono_t.device, dtype=torch.float32)
    for first in range(0, n_frames, 2000):
        count = min(2000, n_frames - first)
        seg = padded[first * HOP : (first + count - 1) * HOP + n_fft]
        spec = torch.stft(seg, n_fft, hop_length=HOP, window=win, center=False, return_complex=True)
        out[first : first + count] = spec.abs().square().T
    return out


def _moving_avg_1d(x: torch.Tensor, radius: int) -> torch.Tensor:
    # x: [T]
    k = 2 * radius + 1
    padded = F.pad(x.view(1, 1, -1), (radius, radius), mode="replicate")
    return F.avg_pool1d(padded, kernel_size=k, stride=1).view(-1)


@torch.inference_mode()
def extract_stem_features(
    stereo_wav: np.ndarray, device: str = "cuda", reuse_mel: np.ndarray | None = None
) -> dict[str, np.ndarray]:
    """Separate audio with htdemucs into 4 stems and compute 100 Hz mel, stem_mel, stem_dyn, and drum-free chroma.

    Returns dict of float16 arrays:
      mel:      [T, 80, 3]
      stem_mel: [T, 4, 24]
      stem_dyn: [T, 4, 4]   (energy, flux, 2s riser slope, spectral centroid)
      chroma:   [T, 12]     (from bass + other + vocals, zero drum bleed)
    """
    from demucs.apply import apply_model

    mono = stereo_wav.mean(axis=0).astype(np.float32)
    n_frames = len(mono) // HOP + 1
    if reuse_mel is not None and len(reuse_mel) == n_frames:
        mel_mix = reuse_mel.astype(np.float16)
    else:
        mel_mix, _, _ = extract_features(mono, device)

    demucs = _get_demucs(device)
    src_order = [demucs.sources.index(name) for name in STEM_NAMES]
    x = torch.from_numpy(stereo_wav[None]).to(device)
    use_amp = str(device).startswith("cuda") and torch.cuda.is_bf16_supported()
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
        stems = apply_model(demucs, x, shifts=0, split=True, overlap=0.15, progress=False)[0]
    # Reorder to [drums, bass, other, vocals] and downmix each stem to mono [4, samples]
    stems_mono = stems[src_order].float().mean(dim=1)  # [4, S]

    fb, win = _stem_mel_fb(2048)
    fb = fb.to(device)
    win = win.to(device)
    mel_bins = torch.linspace(0.0, 1.0, STEM_MELS, device=device)

    stem_mel = torch.empty(n_frames, N_STEMS, STEM_MELS, device=device, dtype=torch.float32)
    stem_dyn = torch.empty(n_frames, N_STEMS, STEM_DYN_DIM, device=device, dtype=torch.float32)

    for s_idx in range(N_STEMS):
        pwr = _stft_power(stems_mono[s_idx], 2048, win, n_frames)  # [T, 1025]
        m = fb @ pwr.T  # [24, T]
        lm = torch.log(m + 1e-5).T  # [T, 24]
        lm_norm = (lm - lm.mean()) / (lm.std(unbiased=False) + 1e-5)
        stem_mel[:, s_idx, :] = lm_norm

        # 1. Standardized per-stem log energy
        e = torch.log(pwr.mean(dim=-1) + 1e-7)  # [T]
        e_norm = (e - e.mean()) / (e.std(unbiased=False) + 1e-5)
        # 2. Fast onset flux (positive frame-to-frame jump in log-mel)
        flux = F.relu(lm_norm[1:] - lm_norm[:-1]).mean(dim=-1)
        flux = F.pad(flux, (1, 0))
        flux_norm = (flux - flux.mean()) / (flux.std(unbiased=False) + 1e-5)
        # 3. 2-second riser slope: future 1s average minus past 2s average (lights up 2-4s build-ups!)
        smooth_e = _moving_avg_1d(e_norm, radius=35)  # 0.7s smooth
        past_e = torch.roll(smooth_e, shifts=150)
        past_e[:150] = smooth_e[:150]
        fut_e = torch.roll(smooth_e, shifts=-75)
        fut_e[-75:] = smooth_e[-75:]
        riser = (fut_e - past_e).clamp(-4.0, 4.0)
        # 4. Spectral centroid (brightness / pitch sweep height)
        w_spec = m.T + 1e-6  # [T, 24]
        cent = (w_spec * mel_bins[None, :]).sum(dim=-1) / w_spec.sum(dim=-1)
        cent_norm = (cent - cent.mean()) / (cent.std(unbiased=False) + 1e-5)

        stem_dyn[:, s_idx, 0] = e_norm
        stem_dyn[:, s_idx, 1] = flux_norm
        stem_dyn[:, s_idx, 2] = riser
        stem_dyn[:, s_idx, 3] = cent_norm

    # Clean drum-free harmonic chroma from bass + other + vocals
    harm_mono = stems_mono[1] + stems_mono[2] + stems_mono[3]
    if 4096 not in _HARM_CHROMA_FB:
        _HARM_CHROMA_FB[4096] = _chroma_filterbank(4096)
    cfb = _HARM_CHROMA_FB[4096].to(device)
    h_win = torch.hann_window(4096, device=device)
    h_pwr = _stft_power(harm_mono, 4096, h_win, n_frames)
    ch = torch.log1p(100.0 * (cfb @ h_pwr.T)).T  # [T, 12]
    ch = ch / (ch.norm(dim=-1, keepdim=True) + 1e-5)

    return {
        "mel": mel_mix,
        "stem_mel": stem_mel.half().cpu().numpy(),
        "stem_dyn": stem_dyn.half().cpu().numpy(),
        "chroma": ch.half().cpu().numpy(),
    }
