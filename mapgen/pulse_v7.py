"""Frozen beat evidence for audio-only evaluation, post-training, and inference."""
from __future__ import annotations

import argparse
import hashlib
import inspect
import io
import json
from pathlib import Path
import time
from urllib.request import urlopen

import numpy as np
import soxr
import torch
import torch.nn.functional as F

from .corpus_v7 import location, save_bytes
from .decode_v7 import decode

CHECKPOINT = "https://cloud.cp.jku.at/public.php/dav/files/7ik4RrBKTS273gp/final0.ckpt"
SHA256 = "8c328b45f59d8dd3dff219253ff6a8d6482be57d0133a29140e2febbf8eb8331"

_SLANEY_CACHE: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}


def _slaney_mel_bank(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact Slaney mel filterbank + Hann window matching beat_this LogMelSpect without torchaudio."""
    key = str(device)
    if key not in _SLANEY_CACHE:
        n_freqs, f_min, f_max, n_mels, sr = 513, 30.0, 11000.0, 128, 22050
        f_sp = 200.0 / 3.0
        min_log_hz = 1000.0
        min_log_mel = min_log_hz / f_sp
        logstep = np.log(6.4) / 27.0
        all_freqs = np.linspace(0.0, sr // 2, n_freqs, dtype=np.float64)
        m_min = f_min / f_sp
        m_max = min_log_mel + np.log(f_max / min_log_hz) / logstep
        m_pts = np.linspace(m_min, m_max, n_mels + 2)
        f_pts = np.where(m_pts >= min_log_mel, min_log_hz * np.exp(logstep * (m_pts - min_log_mel)), f_sp * m_pts)
        f_diff = f_pts[1:] - f_pts[:-1]
        slopes = f_pts[None, :] - all_freqs[:, None]
        fb = np.maximum(0.0, np.minimum(-slopes[:, :-2] / f_diff[:-1], slopes[:, 2:] / f_diff[1:]))
        _SLANEY_CACHE[key] = (
            torch.from_numpy(fb.astype(np.float32)).to(device),
            torch.hann_window(1024, device=device, dtype=torch.float32),
        )
    return _SLANEY_CACHE[key]


class BeatPrior:
    def __init__(self, weights, device="cuda"):
        from beat_this.model.beat_tracker import BeatThis
        from beat_this.utils import replace_state_dict_key
        from .init_v7 import skip_param_init

        path = weights / "beat-this/final0.ckpt"
        if not path.exists():
            with urlopen(CHECKPOINT, timeout=120) as response:
                save_bytes(path, response.read())
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != SHA256:
            raise ValueError(f"Incorrect Beat This! checkpoint at {path}")
        ckpt = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
        hparams = {
            k: v for k, v in ckpt["hyper_parameters"].items()
            if k in set(inspect.signature(BeatThis).parameters)
        }
        self.device = torch.device(device)
        self.float16 = self.device.type == "cuda"
        with skip_param_init():
            model = BeatThis(**hparams)
        state = replace_state_dict_key(ckpt["state_dict"], "model.", "")
        is_cuda = self.float16
        loaded = {
            k: v.to(
                device=self.device,
                dtype=torch.float16 if (is_cuda and v.is_floating_point() and v.ndim >= 2) else v.dtype,
                non_blocking=is_cuda,
            )
            for k, v in state.items()
        }
        model.load_state_dict(loaded, assign=True)
        self.model = model.to(device=self.device).eval().requires_grad_(False)

    @torch.inference_mode()
    def __call__(self, stereo=None, *, mono_22k=None):
        if mono_22k is None:
            mono = stereo.mean(0) if stereo.ndim == 2 else stereo
            mono_22k = soxr.resample(mono, 44100, 22050)
        sig = torch.as_tensor(mono_22k, dtype=torch.float32, device=self.device)
        fb, win = _slaney_mel_bank(self.device)
        spec = torch.stft(
            sig, n_fft=1024, hop_length=441, win_length=1024, window=win,
            center=True, pad_mode="reflect", normalized=True, onesided=True, return_complex=True,
        )
        spect = torch.log1p(1000.0 * (spec.abs().T @ fb))
        full_size = spect.shape[0]
        chunk_size, border_size = 1500, 6
        starts = np.arange(-border_size, full_size - border_size, chunk_size - 2 * border_size)
        if full_size > chunk_size - 2 * border_size:
            starts[-1] = full_size - (chunk_size - border_size)
        chunks = [
            F.pad(
                spect[max(int(s), 0) : min(int(s) + chunk_size, full_size)],
                (0, 0, max(0, -int(s)), max(0, min(border_size, int(s) + chunk_size - full_size))),
            )
            for s in starts
        ]
        preds_b, preds_d = [], []
        with torch.autocast(enabled=self.float16, device_type=self.device.type, dtype=torch.float16):
            if len(chunks) > 1 and all(c.shape[0] == chunks[0].shape[0] for c in chunks):
                for pos in range(0, len(chunks), 8):
                    out = self.model(torch.stack(chunks[pos : pos + 8]))
                    preds_b.extend(out["beat"].unbind(0))
                    preds_d.extend(out["downbeat"].unbind(0))
            else:
                for c in chunks:
                    out = self.model(c.unsqueeze(0))
                    preds_b.append(out["beat"][0])
                    preds_d.append(out["downbeat"][0])
        beat = torch.full((full_size,), -1000.0, device=self.device, dtype=torch.float32)
        down = torch.full((full_size,), -1000.0, device=self.device, dtype=torch.float32)
        for s, pb, pd in zip(reversed(starts), reversed(preds_b), reversed(preds_d)):
            lo = int(s) + border_size
            pb_c = pb[border_size:-border_size].float()
            pd_c = pd[border_size:-border_size].float()
            beat[lo : lo + len(pb_c)] = pb_c
            down[lo : lo + len(pd_c)] = pd_c
        return torch.stack((beat, down), -1).sigmoid().half().cpu().numpy()


def rollout_order(records, seed=7117, count=5000):
    """Sample complete training charts without replacement or reuse of held-out groups."""
    candidates = [r for r in records if r["split"]=="train" and not r["chart_only"] and
                  4<=r["q"]<=30 and r["events"]<=6600]
    weights = np.array([r["quality"]**2 * (3 if 9<=r["q"]<=16 else 1)
                        for r in candidates])
    rng = np.random.default_rng(seed)
    ids = rng.choice(len(candidates), count, replace=False, p=weights/weights.sum())
    return [candidates[i]["id"] for i in ids]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--count", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=7117)
    args = parser.parse_args()
    root = args.cache
    rows = json.loads((root / "compiled.json").read_text())["records"]
    index = {x["id"]: x for x in rows}
    keys = [k for name in ("dev.json", "test.json") for k in json.loads((root/name).read_text())]
    rollout = rollout_order(rows, args.seed, args.count)
    (root/"rollouts.json").write_text(json.dumps(rollout))
    songs = list(dict.fromkeys([index[k]["audio"] for k in keys + rollout]))
    print(len(songs), "recordings", flush=True)
    net = BeatPrior(args.weights, args.device)
    t0 = time.monotonic()
    for i, key in enumerate(songs, 1):
        output = location(root,"beats",key,".npy")
        if not output.exists():
            output.parent.mkdir(exist_ok=True,parents=True)
            data = location(root,"audio",key,".audio").read_bytes()
            tmp = output.with_suffix(".writing.npy")
            np.save(tmp, net(decode(data)))
            tmp.replace(output)
        if i%100==0 or i in (24,len(songs)):
            print(i, "ready", round(time.monotonic()-t0,1), flush=True)


if __name__ == "__main__":
    main()
