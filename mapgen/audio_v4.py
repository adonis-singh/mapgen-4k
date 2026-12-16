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
_STEM_FB: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor]] = {}
_HARM_CHROMA_FB: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor]] = {}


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


def _fast_mha_sdpa(mha, q, k, v):
    B, Tq, C = q.shape
    Tk = k.shape[1]
    H = mha.num_heads
    D = C // H
    w, b = mha.in_proj_weight, mha.in_proj_bias
    qb, kb, vb = q.to(w.dtype), k.to(w.dtype), v.to(w.dtype)
    if q is k and k is v:
        qh, kh, vh = F.linear(qb, w, b).view(B, Tq, 3, H, D).permute(2, 0, 3, 1, 4).unbind(0)
    else:
        wq, wk, wv = w.chunk(3, dim=0)
        bq, bk, bv = b.chunk(3, dim=0) if b is not None else (None, None, None)
        qh = F.linear(qb, wq, bq).view(B, Tq, H, D).transpose(1, 2)
        kh = F.linear(kb, wk, bk).view(B, Tk, H, D).transpose(1, 2)
        vh = F.linear(vb, wv, bv).view(B, Tk, H, D).transpose(1, 2)
    out = F.scaled_dot_product_attention(qh, kh, vh).transpose(1, 2).reshape(B, Tq, C)
    return F.linear(out, mha.out_proj.weight, mha.out_proj.bias)


def _optimize_htdemucs_cuda(dm):
    """Enable direct BF16 SDPA, cached positional encodings, cached STFT window, and NHWC 2D convs."""
    from einops import rearrange
    from demucs.transformer import create_2d_sin_embedding

    for m in dm.modules():
        if isinstance(m, (torch.nn.Conv1d, torch.nn.Conv2d, torch.nn.ConvTranspose1d,
                          torch.nn.ConvTranspose2d, torch.nn.Linear, torch.nn.MultiheadAttention)):
            m.to(torch.bfloat16)
        if isinstance(m, (torch.nn.Conv2d, torch.nn.ConvTranspose2d)):
            m.to(memory_format=torch.channels_last)

    orig_mag = dm._magnitude
    dm._magnitude = lambda z: orig_mag(z).to(memory_format=torch.channels_last)

    ct = dm.crosstransformer
    if ct is not None:
        pos_cache = {}
        for layer in list(ct.layers) + list(ct.layers_t):
            if hasattr(layer, "self_attn"):
                layer._sa_block = (
                    lambda mha: lambda x, attn_mask=None, key_padding_mask=None, is_causal=False:
                        _fast_mha_sdpa(mha, x, x, x)
                )(layer.self_attn)
            if hasattr(layer, "cross_attn"):
                layer._ca_block = (
                    lambda mha: lambda q, k, attn_mask=None: _fast_mha_sdpa(mha, q, k, k)
                )(layer.cross_attn)

        def fast_ct_fwd(x, xt):
            B, C, Fr, T1 = x.shape
            k2 = ("2d", C, Fr, T1, x.device)
            if k2 not in pos_cache:
                pe = create_2d_sin_embedding(C, Fr, T1, x.device, ct.max_period)
                pos_cache[k2] = rearrange(pe, "b c fr t1 -> b (t1 fr) c") * ct.weight_pos_embed
            x = rearrange(x, "b c fr t1 -> b (t1 fr) c")
            x = ct.norm_in(x) + pos_cache[k2]
            B, C, T2 = xt.shape
            xt = rearrange(xt, "b c t2 -> b t2 c")
            k1 = ("1d", T2, C, x.device)
            if k1 not in pos_cache:
                pe1 = ct._get_pos_embedding(T2, 1, C, x.device)
                pos_cache[k1] = rearrange(pe1, "t2 b c -> b t2 c") * ct.weight_pos_embed
            xt = ct.norm_in_t(xt) + pos_cache[k1]
            for idx in range(ct.num_layers):
                if idx % 2 == ct.classic_parity:
                    x = ct.layers[idx](x)
                    xt = ct.layers_t[idx](xt)
                else:
                    old_x = x
                    x = ct.layers[idx](x, xt)
                    xt = ct.layers_t[idx](xt, old_x)
            return rearrange(x, "b (t1 fr) c -> b c fr t1", t1=T1), rearrange(xt, "b t2 c -> b c t2")

        ct.forward = fast_ct_fwd
    return dm


def preload_demucs_cpu():
    """Load HTDemucs safetensors + meta shell on CPU so GPU transfer is instant when BeatPrior finishes."""
    import json
    import yaml
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open
    from demucs.hf import _decode_json, _unflatten_state
    from demucs.htdemucs import HTDemucs
    from .init_v7 import skip_param_init

    repo_id = "adefossez/HTDemucs"
    with open(hf_hub_download(repo_id, "htdemucs.yaml")) as f:
        bag = yaml.safe_load(f)
    st_path = hf_hub_download(repo_id, f"{bag['models'][0]}.safetensors")
    with safe_open(str(st_path), framework="pt", device="cpu") as sf:
        meta = sf.metadata()
        tensors = {k: sf.get_tensor(k) for k in sf.keys()}
    args = _decode_json(json.loads(meta["args"]))
    kwargs = _decode_json(json.loads(meta["kwargs"]))
    state = _unflatten_state(tensors, json.loads(meta["structure"])) if "structure" in meta else tensors
    with skip_param_init():
        dm = HTDemucs(*args, **kwargs)
    return dm, state


def load_demucs_model(device: str, preloaded=None):
    """Materialize HTDemucs directly onto `device` with BF16/NHWC/SDPA inference optimizations on CUDA."""
    dm, state = preload_demucs_cpu() if preloaded is None else preloaded
    target = torch.device(device)
    is_cuda = target.type == "cuda"
    gpu_state = {k: v.to(device=target, non_blocking=is_cuda).float() for k, v in state.items()}
    dm.load_state_dict(gpu_state, assign=True)
    dm.to(device=target).eval().requires_grad_(False)
    if is_cuda:
        _optimize_htdemucs_cuda(dm)
    return dm


def _get_demucs(device: str):
    global _DEMUCS_MODEL
    if _DEMUCS_MODEL is None:
        from demucs.apply import BagOfModels
        _DEMUCS_MODEL = BagOfModels([load_demucs_model(device)])
    return _DEMUCS_MODEL


def release_demucs():
    global _DEMUCS_MODEL
    _DEMUCS_MODEL = None


def _stem_mel_fb(n_fft: int = 2048, device: str = "cpu") -> tuple[torch.Tensor, torch.Tensor]:
    key = (n_fft, str(device))
    if key not in _STEM_FB:
        cpu_key = (n_fft, "cpu")
        if cpu_key not in _STEM_FB:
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
            _STEM_FB[cpu_key] = (torch.from_numpy(fb), torch.hann_window(n_fft))
        fb_c, win_c = _STEM_FB[cpu_key]
        _STEM_FB[key] = (fb_c.to(device), win_c.to(device))
    return _STEM_FB[key]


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
    ckey = (4096, str(device))
    if ckey not in _HARM_CHROMA_FB:
        _HARM_CHROMA_FB[ckey] = (_chroma_filterbank(4096).to(device), torch.hann_window(4096, device=device))
    cfb, h_win = _HARM_CHROMA_FB[ckey]
    h_pwr = _stft_power(harm_mono, 4096, h_win, n_frames)
    ch = torch.log1p(100.0 * (cfb @ h_pwr.T)).T  # [T, 12]
    ch = ch / (ch.norm(dim=-1, keepdim=True) + 1e-5)

    return {
        "mel": mel_mix,
        "stem_mel": stem_mel.half().cpu().numpy(),
        "stem_dyn": stem_dyn.half().cpu().numpy(),
        "chroma": ch.half().cpu().numpy(),
    }
