"""Mapgen v5 audio pipeline: batched GPU Demucs 4-stems -> single compact [T, 188] float16 tensor per song.

Layout of [T, 188] at 100 Hz (4.9 MB/song for a 2.2 min track):
  [  0: 64] mix_mel   : 64-bin sharp transient log-mel (n_fft=512, 11.6 ms window)
  [ 64:160] stem_mel  : 4 stems (drums, bass, other, vocals) x 24 log-mel bins (n_fft=2048)
  [160:176] stem_dyn  : 4 stems x 4 dynamics (log_energy, flux, 2s_riser_slope, spectral_centroid)
  [176:188] chroma    : 12-bin drum-free harmonic chroma (bass + other + vocals)
"""

import numpy as np
import torch
from torch.nn import functional as F

from .audio import _chroma_filterbank
from .audio_v4 import (
    N_STEMS,
    STEM_DYN_DIM,
    STEM_MELS,
    STEM_NAMES,
    _get_demucs,
    _moving_avg_1d,
    _stem_mel_fb,
    _stft_power,
)
from .config import FMAX, FMIN, HOP, SR

MIX_MELS = 64
FEAT_DIM_V5 = MIX_MELS + N_STEMS * STEM_MELS + N_STEMS * STEM_DYN_DIM + 12  # 188

SLICE_MIX = slice(0, 64)
SLICE_STEM_MEL = slice(64, 160)
SLICE_STEM_DYN = slice(160, 176)
SLICE_CHROMA = slice(176, 188)

_MIX_FB_CACHE: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
_HARM_CFB_CACHE: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
_MEL_BINS_CACHE: dict[str, torch.Tensor] = {}


def split_features_v5(feat: np.ndarray | torch.Tensor):
    """Unpack [..., 188] into (mix_mel [...,64], stem_mel [...,4,24], stem_dyn [...,4,4], chroma [...,12])."""
    lead = feat.shape[:-1]
    mix = feat[..., SLICE_MIX]
    sm = feat[..., SLICE_STEM_MEL].reshape(*lead, N_STEMS, STEM_MELS)
    sd = feat[..., SLICE_STEM_DYN].reshape(*lead, N_STEMS, STEM_DYN_DIM)
    ch = feat[..., SLICE_CHROMA]
    return mix, sm, sd, ch


def _mix_mel_fb(device="cpu"):
    key = str(device)
    if key not in _MIX_FB_CACHE:
        if "cpu" not in _MIX_FB_CACHE:
            n_fft = 512
            n_bins = n_fft // 2 + 1
            freqs = np.linspace(0, SR / 2, n_bins)
            mel_lo = 2595.0 * np.log10(1.0 + FMIN / 700.0)
            mel_hi = 2595.0 * np.log10(1.0 + FMAX / 700.0)
            pts = 700.0 * (10.0 ** (np.linspace(mel_lo, mel_hi, MIX_MELS + 2) / 2595.0) - 1.0)
            fb = np.zeros((MIX_MELS, n_bins), dtype=np.float32)
            for i in range(MIX_MELS):
                lo, mid, hi = pts[i], pts[i + 1], pts[i + 2]
                fb[i] = np.clip(
                    np.minimum((freqs - lo) / (mid - lo), (hi - freqs) / (hi - mid)), 0.0, None
                )
            _MIX_FB_CACHE["cpu"] = (torch.from_numpy(fb), torch.hann_window(n_fft))
        fb_c, win_c = _MIX_FB_CACHE["cpu"]
        _MIX_FB_CACHE[key] = (fb_c.to(device), win_c.to(device))
    return _MIX_FB_CACHE[key]


def _harm_chroma_fb(device="cpu"):
    key = str(device)
    if key not in _HARM_CFB_CACHE:
        if "cpu" not in _HARM_CFB_CACHE:
            _HARM_CFB_CACHE["cpu"] = (_chroma_filterbank(4096), torch.hann_window(4096))
        fb_c, win_c = _HARM_CFB_CACHE["cpu"]
        _HARM_CFB_CACHE[key] = (fb_c.to(device), win_c.to(device))
    return _HARM_CFB_CACHE[key]


def _build_chunks_for_song(wav_2d: np.ndarray, seg: int, stride: int):
    """Slice [2, S] stereo audio into normalized overlapping chunks for batched Demucs."""
    ref = wav_2d.mean(axis=0)
    mean = float(ref.mean())
    std = float(ref.std()) + 1e-8
    norm = (wav_2d - mean) / std
    S = norm.shape[1]
    starts = list(range(0, max(1, S - seg + 1), stride))
    if not starts or starts[-1] + seg < S:
        starts.append(max(0, S - seg))
    chunks = np.zeros((len(starts), 2, seg), dtype=np.float32)
    lens = []
    for i, st in enumerate(starts):
        ln = min(seg, S - st)
        chunks[i, :, :ln] = norm[:, st : st + ln]
        lens.append(ln)
    return chunks, starts, lens, mean, std, S


def mix_log_mel(mono_mix: torch.Tensor) -> torch.Tensor:
    """Normalized 64-band mix used for both model input and playtest scoring."""
    n_frames = mono_mix.numel() // HOP + 1
    fb, win = _mix_mel_fb(mono_mix.device)
    power = _stft_power(mono_mix, 512, win, n_frames)
    mel = torch.log(fb @ power.T + 1e-5).T
    return (mel - mel.mean()) / (mel.std(unbiased=False) + 1e-5)


def _stems_to_feat_v5(
    mono_mix: torch.Tensor,
    stems_mono: torch.Tensor,
    device: str,
    *, return_device: bool = False,
) -> np.ndarray | torch.Tensor:
    """Compute compact [T, 188] float16 features on GPU from mono mix + 4 mono stems."""
    n_frames = mono_mix.numel() // HOP + 1
    out = torch.empty(n_frames, FEAT_DIM_V5, device=device, dtype=torch.float32)

    # 1. Sharp 64-bin mix log-mel (n_fft=512 -> 11.6 ms window)
    out[:, SLICE_MIX] = mix_log_mel(mono_mix)

    # 2. Per-stem 24-bin log-mel + 4 dynamics (batched STFT across all 4 stems)
    s_fb, s_win = _stem_mel_fb(2048, device)
    dev_key = str(device)
    if dev_key not in _MEL_BINS_CACHE:
        _MEL_BINS_CACHE[dev_key] = torch.linspace(0.0, 1.0, STEM_MELS, device=device)
    mel_bins = _MEL_BINS_CACHE[dev_key]

    pad = 1024
    mode = "constant" if stems_mono.shape[1] <= pad else "reflect"
    padded = F.pad(stems_mono.unsqueeze(0), (pad, pad), mode=mode).squeeze(0)
    m_all = torch.empty(N_STEMS, STEM_MELS, n_frames, device=device, dtype=torch.float32)
    e_all = torch.empty(N_STEMS, n_frames, device=device, dtype=torch.float32)
    for first in range(0, n_frames, 2000):
        count = min(2000, n_frames - first)
        seg = padded[:, first * HOP : (first + count - 1) * HOP + 2048]
        spec = torch.stft(seg, 2048, hop_length=HOP, window=s_win, center=False, return_complex=True)
        pwr = spec.abs().square()  # [4, 1025, count]
        m_all[:, :, first : first + count] = torch.matmul(s_fb, pwr)
        e_all[:, first : first + count] = torch.log(pwr.mean(dim=1) + 1e-7)
    del padded

    for s_idx in range(N_STEMS):
        m = m_all[s_idx]  # [24, T]
        lm = torch.log(m + 1e-5).T  # [T, 24]
        lm_norm = (lm - lm.mean()) / (lm.std(unbiased=False) + 1e-5)
        out[:, 64 + s_idx * STEM_MELS : 64 + (s_idx + 1) * STEM_MELS] = lm_norm

        e = e_all[s_idx]
        e_norm = (e - e.mean()) / (e.std(unbiased=False) + 1e-5)

        flux = F.relu(lm_norm[1:] - lm_norm[:-1]).mean(dim=-1)
        flux = F.pad(flux, (1, 0))
        flux_norm = (flux - flux.mean()) / (flux.std(unbiased=False) + 1e-5)

        smooth_e = _moving_avg_1d(e_norm, radius=35)
        past_e = torch.roll(smooth_e, shifts=150)
        past_e[:150] = smooth_e[:150]
        fut_e = torch.roll(smooth_e, shifts=-75)
        fut_e[-75:] = smooth_e[-75:]
        riser = (fut_e - past_e).clamp(-4.0, 4.0)

        w_spec = m.T + 1e-6
        cent = (w_spec * mel_bins[None, :]).sum(dim=-1) / w_spec.sum(dim=-1)
        cent_norm = (cent - cent.mean()) / (cent.std(unbiased=False) + 1e-5)

        base = 160 + s_idx * STEM_DYN_DIM
        out[:, base + 0] = e_norm
        out[:, base + 1] = flux_norm
        out[:, base + 2] = riser
        out[:, base + 3] = cent_norm
    del m_all, e_all

    # 3. Clean drum-free harmonic chroma (bass + other + vocals)
    harm = stems_mono[1] + stems_mono[2] + stems_mono[3]
    cfb, cwin = _harm_chroma_fb(device)
    h_pwr = _stft_power(harm, 4096, cwin, n_frames)
    ch = torch.log1p(100.0 * (cfb @ h_pwr.T)).T
    ch = ch / (ch.norm(dim=-1, keepdim=True) + 1e-5)
    out[:, SLICE_CHROMA] = ch

    return out if return_device else out.half().cpu().numpy()


@torch.inference_mode()
def extract_features_v5_batch(
    stereo_wavs: list[np.ndarray],
    device: str = "cuda",
    chunk_batch_size: int = 16,
    overlap: float = 0.12,
) -> list[np.ndarray]:
    """Batched GPU Demucs 4-stem extraction across 1..N songs simultaneously.

    Packs all 7.8s chunks from all songs in `stereo_wavs` into large GPU batches
    (saturating L4 / A100 / H100 Tensor Cores) and returns a list of [T_i, 188] float16 arrays.
    """
    if not stereo_wavs:
        return []
    demucs = _get_demucs(device)
    sub_m = demucs.models[0] if hasattr(demucs, "models") else demucs
    seg = int(round(sub_m.segment * sub_m.samplerate))
    stride = int(round((1.0 - overlap) * seg))
    src_order = [demucs.sources.index(name) for name in STEM_NAMES]
    use_amp = str(device).startswith("cuda") and torch.cuda.is_bf16_supported()

    # Slice all songs into one flat chunk list
    meta = []
    chunk_list = []
    offset = 0
    for wav in stereo_wavs:
        chunks, starts, lens, mean, std, S = _build_chunks_for_song(wav, seg, stride)
        n_c = len(starts)
        chunk_list.append(chunks)
        meta.append((offset, n_c, starts, lens, mean, std, S))
        offset += n_c

    all_chunks = np.concatenate(chunk_list, axis=0)  # [TotalChunks, 2, seg]
    n_total = len(all_chunks)

    # Triangular overlap-add weight on device
    w = torch.cat(
        [
            torch.arange(1, seg // 2 + 1, device=device, dtype=torch.float32),
            torch.arange(seg - seg // 2, 0, -1, device=device, dtype=torch.float32),
        ]
    )
    w = (w / w.max()).view(1, seg)

    # Run batched Demucs forward pass and keep mono stems [TotalChunks, 4, seg] on CPU/GPU
    all_mono_outs = torch.empty((n_total, N_STEMS, seg), dtype=torch.float16, device="cpu")
    for b0 in range(0, n_total, chunk_batch_size):
        b_in = torch.from_numpy(all_chunks[b0 : b0 + chunk_batch_size]).to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            if hasattr(demucs, "models"):
                y = sum(sm(b_in) for sm in demucs.models) / len(demucs.models)
            else:
                y = demucs(b_in)
        # Reorder to [drums, bass, other, vocals] and downmix stereo->mono immediately (halves memory!)
        y_mono = y[:, src_order].float().mean(dim=2).half().cpu()
        all_mono_outs[b0 : b0 + len(b_in)] = y_mono

    # Overlap-add and compute compact [T, 188] features per song on GPU
    results = []
    for wav, (off, n_c, starts, lens, mean, std, S) in zip(stereo_wavs, meta):
        song_chunks = all_mono_outs[off : off + n_c].to(device, dtype=torch.float32)
        acc = torch.zeros((N_STEMS, S), device=device, dtype=torch.float32)
        wsum = torch.zeros((1, S), device=device, dtype=torch.float32)
        for i, (st, ln) in enumerate(zip(starts, lens)):
            acc[:, st : st + ln] += song_chunks[i, :, :ln] * w[:, :ln]
            wsum[:, st : st + ln] += w[:, :ln]
        stems_mono = (acc / wsum.clamp_min(1e-8)) * std + mean
        mono_mix = torch.from_numpy(wav.mean(axis=0).astype(np.float32)).to(device)
        results.append(_stems_to_feat_v5(mono_mix, stems_mono, device))

    return results


def extract_features_v5(
    stereo_wav: np.ndarray,
    device: str = "cuda",
    chunk_batch_size: int = 4,
    overlap: float = 0.12,
) -> np.ndarray:
    """Single-song wrapper returning [T, 188] float16."""
    return extract_features_v5_batch(
        [stereo_wav], device=device, chunk_batch_size=chunk_batch_size, overlap=overlap
    )[0]
