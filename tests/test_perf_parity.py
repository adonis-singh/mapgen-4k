"""Regression tests for generation performance optimizations and exact mathematical parity."""
from __future__ import annotations

import bisect
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from mapgen.analysis_v7 import analyse_chart
from mapgen.critic_v7 import audio_context, audio_context_base, audio_context_for_q
from mapgen.data_v7 import collate, generation_input
from mapgen.events_v7 import DOWN, GAP, ROW_GAP, TAP, UP, encode, limits, nearest
from mapgen.export import ChartDiff, write_mapset
from mapgen.metrics_v7 import ArticulationEvidence, audio_evidence, measure
from mapgen.models_v7 import CONFIGS, HEAD, MapPolicy, rotary, rotate
from mapgen.policy_v7 import Sampling
from mapgen.sample_v7 import Sampler, events_from_rollout
from mapgen.signal_ops import (
    binary_closing_1d,
    expit,
    find_peaks_1d,
    gaussian_filter1d,
    maximum_filter1d,
    minimum_filter1d,
    savgol_linear,
    uniform_filter1d,
)
from mapgen.speech import _voice_fast_metrics
from mapgen.timing_v7 import clock_grid


def _reference_encode(notes, clock, duration):
    first, end = limits(clock, duration)
    finish = int(round(clock[end - 1]))
    rows, onsets, holds, heads = {}, [], [], []
    following = [10**9] * 4
    for t, lane, tail in sorted(np.asarray(notes).tolist()):
        t, lane, tail = int(t), int(lane), int(tail)
        if t < 0 or t > duration:
            continue
        if not onsets or t - onsets[-1] >= ROW_GAP:
            onsets.append(t)
            rows[t] = 0
        start = onsets[-1]
        if rows[start] & (3 << (2 * lane)):
            continue
        rows[start] |= TAP << (2 * lane)
        heads.append((start, lane, tail))
    for start, lane, tail in reversed(heads):
        latest = min(finish, following[lane] - GAP)
        following[lane] = start
        if tail > start and latest >= start + GAP:
            holds.append((min(tail, latest), start, latest, lane))
    times = onsets.copy()
    for desired, start, latest, lane in sorted(holds):
        lo = start + GAP
        desired = max(lo, desired)
        i = bisect.bisect_left(times, desired)
        left = times[i - 1] if i else -10**9
        right = times[i] if i < len(times) else 10**9
        options = [t for t in (left, right) if lo <= t <= latest and abs(t - desired) < ROW_GAP]
        if options:
            t = min(options, key=lambda x: abs(x - desired))
        elif max(lo, left + ROW_GAP) <= min(latest, right - ROW_GAP):
            t = max(lo, left + ROW_GAP, min(desired, latest, right - ROW_GAP))
            times.insert(i, t)
            rows[t] = 0
        else:
            continue
        rows[start] += (DOWN - TAP) << (2 * lane)
        rows[t] |= UP << (2 * lane)
    ms = np.asarray(times, dtype=np.int32)
    ticks = nearest(clock, ms).clip(first, end - 1).astype(np.int32)
    tokens = np.array([rows[t] for t in times], np.int16)
    return ticks, tokens, ms


def _synthetic_audio(n=2400):
    rng = np.random.default_rng(13)

    def z(k, d):
        return rng.integers(-35, 36, (k, d), dtype=np.int8)

    return dict(
        fast=z(n, 80),
        mid=z(n // 4, 204),
        piano=z(n // 4, 176).clip(0).astype(np.uint8),
        flux=np.abs(z(n, 2).astype(np.float16)) / 10,
        beat_prior=rng.random((n // 2, 2)).astype(np.float16),
    )


class TestSignalOpsParity(unittest.TestCase):
    def test_matches_scipy_when_available(self):
        try:
            from scipy import ndimage, signal, special
        except ImportError:
            self.skipTest("scipy not installed in this environment")
        rng = np.random.default_rng(42)
        x1 = rng.standard_normal(1023)
        x2 = rng.standard_normal((500, 12))

        np.testing.assert_allclose(expit(x1), special.expit(x1), atol=1e-12)
        for size in (4, 7, 50, 100):
            for mode in ("reflect", "constant"):
                np.testing.assert_allclose(
                    uniform_filter1d(x1, size, mode=mode),
                    ndimage.uniform_filter1d(x1, size, mode=mode),
                    atol=1e-11,
                )
        np.testing.assert_allclose(
            uniform_filter1d(x2, 4, axis=0, origin=1, mode="constant"),
            ndimage.uniform_filter1d(x2, 4, axis=0, origin=1, mode="constant"),
            atol=1e-11,
        )
        for size in (3, 8, 51, 70, 141):
            np.testing.assert_allclose(
                maximum_filter1d(x1, size), ndimage.maximum_filter1d(x1, size), atol=1e-12
            )
            np.testing.assert_allclose(
                minimum_filter1d(x1, size), ndimage.minimum_filter1d(x1, size), atol=1e-12
            )
        np.testing.assert_allclose(
            minimum_filter1d(x2, 8, axis=0, origin=-4, mode="constant"),
            ndimage.minimum_filter1d(x2, 8, axis=0, origin=-4, mode="constant"),
            atol=1e-12,
        )
        np.testing.assert_allclose(
            gaussian_filter1d(x1, 1.8), ndimage.gaussian_filter1d(x1, 1.8), atol=1e-11
        )
        mask = x1 > 0.3
        for width in (5, 6, 7):
            np.testing.assert_array_equal(
                binary_closing_1d(mask, width),
                ndimage.binary_closing(mask, np.ones(width)),
            )
        p_got, _ = find_peaks_1d(x1, distance=9, prominence=0.25, height=0.1)
        p_ref, _ = signal.find_peaks(x1, distance=9, prominence=0.25, height=0.1)
        np.testing.assert_array_equal(p_got, p_ref)

        # Include plateau/tie test
        tied = np.array([0.0, 2.0, 0.0, 2.0, 0.0, 3.0, 3.0, 0.0, 2.0, 0.0])
        p_got2, _ = find_peaks_1d(tied, distance=3, prominence=0.5)
        p_ref2, _ = signal.find_peaks(tied, distance=3, prominence=0.5)
        np.testing.assert_array_equal(p_got2, p_ref2)

        y = np.cumsum(np.abs(x1[:200]) + 1.0)
        np.testing.assert_allclose(
            savgol_linear(y, 17), signal.savgol_filter(y, 17, 1), atol=1e-10
        )


class TestCPUPerformanceParity(unittest.TestCase):
    def test_cpp_encode_matches_reference_exact(self):
        clock, _ = clock_grid([[0.0, 400.0, 4.0]], 20000)
        rng = np.random.default_rng(99)
        notes = []
        for t in range(100, 19500, 110):
            lane = int(rng.integers(0, 4))
            tail = t + int(rng.integers(90, 500)) if rng.random() < 0.35 else -1
            notes.append((t, lane, tail))
            if rng.random() < 0.25:
                notes.append((t + int(rng.integers(0, 15)), (lane + 1) % 4, -1))
        # Add edge cases: unsorted, negative, beyond duration, tie release, zero-length hold
        notes.extend([(-50, 0, -1), (25000, 1, -1), (1000, 2, 1005), (500, 3, 900)])
        rng.shuffle(notes)

        got = encode(notes, clock, 20000)
        ref_ticks, ref_tokens, ref_ms = _reference_encode(notes, clock, 20000)
        np.testing.assert_array_equal(got.ticks, ref_ticks)
        np.testing.assert_array_equal(got.tokens, ref_tokens)
        np.testing.assert_array_equal(got.ms, ref_ms)

        empty = encode([], clock, 20000)
        self.assertEqual(len(empty.ticks), 0)

    def test_articulation_sweep_line_matches_dense_reference(self):
        audio = _synthetic_audio(1200)
        ev = audio_evidence(audio)
        clock, _ = clock_grid([[0.0, 400.0, 4.0]], 11990)
        art = ArticulationEvidence(audio, ev["active"], clock, fixed_timing=False)
        # Include overlapping holds, zero-frame hold, and a hold touching the final frame
        notes = [
            (200, 0, 900),
            (450, 1, 1200),
            (600, 2, 850),
            (1500, 3, 1502),
            (3000, 0, -1),
            (11400, 1, 11990),
        ]
        got = art.score(notes)
        # Dense O(N) reference computation
        t, _, end = np.asarray(notes, np.int32).reshape(-1, 3).T
        held = end > t
        heads = (t // 10).clip(0, len(art.rest) - 1)
        tails = (end[held] // 10).clip(0, len(art.rest) - 1)
        delta = np.zeros(len(art.rest), np.int32)
        np.add.at(delta, heads[held], 1)
        np.add.at(delta, tails, -1)
        count = np.cumsum(delta)
        cost = 0.15 * art.rest[heads].sum() + 0.025 * count[art.rest].sum()
        covered = (count > 0) * art.quiet * art.sustain * ~art.rest
        a, b = heads[held] // 4, (tails + 3) // 4
        conf = (art.pitch_sum[b] - art.pitch_sum[a]).max(axis=1) / np.maximum(1, b - a)
        unsup = ((0.40 - conf) / 0.40).clip(0.0, 1.0)
        cost += 0.012 * np.sum(unsup * art.weak[heads[held]] * (tails - heads[held]))
        cost += 5.0 * art.unsupported[heads].sum() / (len(art.rest) / 100)
        cost += 9.0 * np.mean(np.maximum(0, count - 1) * art.quiet)
        ref = float(16.0 * covered.mean() - cost)
        self.assertAlmostEqual(got, ref, places=10)

    def test_analyse_chart_strain_only_matches_full(self):
        clock, _ = clock_grid([[0.0, 400.0, 4.0]], 20000)
        notes = [(200 + i * 160, i % 4, 200 + i * 160 + 200 if i % 5 == 0 else -1) for i in range(100)]
        ev = encode(notes, clock, 20000)
        centres = clock[24::48]
        s_full, p_full = analyse_chart(ev, centres, full_plan=True)
        s_part, p_part = analyse_chart(ev, centres, full_plan=False)
        np.testing.assert_array_equal(s_full, s_part)
        np.testing.assert_array_equal(p_full[:, :12], p_part)

    def test_audio_context_base_matches_full(self):
        audio = _synthetic_audio(1200)
        b = collate([generation_input(audio, np.array([[0.0, 400.0, 4.0]]), 14.5)])
        ref = audio_context(b)
        got = audio_context_for_q(audio_context_base(b), 14.5)
        torch.testing.assert_close(got, ref, atol=0.0, rtol=0.0)

    def test_voice_fast_metrics_matches_measure(self):
        audio = _synthetic_audio(1200)
        ev = audio_evidence(audio)
        clock, _ = clock_grid([[0.0, 400.0, 4.0]], 11990)
        notes = [
            (200, 0, -1), (350, 0, -1), (500, 0, -1), (650, 1, -1),
            (800, 1, 1100), (1150, 1, -1), (1500, 2, -1), (1515, 3, -1),
        ]
        risk = np.linspace(0.1, 0.9, 30, dtype=np.float32)
        full = measure(notes, ev, clock)
        fast = _voice_fast_metrics(notes, risk)
        for key in ("illegal", "close_rows", "imbalance", "single_hand_runs", "finger_chains"):
            self.assertAlmostEqual(fast[key], full[key], places=12)
        self.assertAlmostEqual(fast["critic_mean"], float(risk.mean()), places=12)

    def test_export_stores_compressed_media_and_deflates_charts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            audio_p = root / "song.mp3"
            cover_p = root / "cover.jpg"
            payload = b"ID3" + bytes(range(256)) * 16
            cover_bytes = b"\xff\xd8\xff\xe0" + b"JFIF" * 64
            audio_p.write_bytes(payload)
            cover_p.write_bytes(cover_bytes)
            diffs = [ChartDiff("Auto", [(500, 0, -1), (1000, 1, 1400)], 8.5)]
            paths = write_mapset(
                audio_p, diffs, [[0.0, 500.0, 4.0]], root / "out",
                "Test Song", "Tester", ("qp", "osz", "sm"), qp_cover=cover_p,
            )
            with zipfile.ZipFile(paths["qp"]) as zf:
                infos = {i.filename: i for i in zf.infolist()}
                mp3 = [k for k in infos if k.endswith(".mp3")][0]
                jpg = [k for k in infos if k.endswith(".jpg")][0]
                qua = [k for k in infos if k.endswith(".qua")][0]
                self.assertEqual(infos[mp3].compress_type, zipfile.ZIP_STORED)
                self.assertEqual(infos[jpg].compress_type, zipfile.ZIP_STORED)
                self.assertEqual(infos[qua].compress_type, zipfile.ZIP_DEFLATED)
                self.assertEqual(zf.read(mp3), payload)
                self.assertEqual(zf.read(jpg), cover_bytes)
            with zipfile.ZipFile(paths["osz"]) as zf:
                infos = {i.filename: i for i in zf.infolist()}
                mp3 = [k for k in infos if k.endswith(".mp3")][0]
                osu = [k for k in infos if k.endswith(".osu")][0]
                self.assertEqual(infos[mp3].compress_type, zipfile.ZIP_STORED)
                self.assertEqual(infos[osu].compress_type, zipfile.ZIP_DEFLATED)
                self.assertEqual(zf.read(mp3), payload)
            self.assertTrue(paths["sm"].is_file())

    def test_generation_imports_avoid_scipy(self):
        code = (
            "import sys, mapgen.web_v7, mapgen.generate_v7, mapgen.arrangement, mapgen.speech; "
            "assert 'scipy' not in sys.modules, 'unexpected eager scipy import'"
        )
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required for Triton kernel tests")
class TestCudaKernelParity(unittest.TestCase):
    def test_fused_rmsnorm_qkv_rope_and_swiglu_parity(self):
        from mapgen.kernels_v7 import (
            bf16w_linear,
            bf16w_qkv_rope_kv_write,
            qkv_rope_split,
            rmsnorm,
            swiglu_split,
        )

        torch.manual_seed(321)
        dev = torch.device("cuda")
        B, H, D, T = 12, 4, HEAD, 64
        x = torch.randn(B, H * D, device=dev)
        w_norm = torch.randn(H * D, device=dev)
        out_norm = torch.empty_like(x)
        rmsnorm(x, w_norm, out_norm)
        torch.testing.assert_close(out_norm, F.rms_norm(x, (H * D,), w_norm, 1e-5), atol=1e-5, rtol=1e-5)

        w_lin = torch.randn(192, H * D, device=dev, dtype=torch.bfloat16)
        bias = torch.randn(192, device=dev)
        res = torch.randn(B, 192, device=dev)
        out_lin = torch.empty(B, 192, device=dev)
        bf16w_linear(x, w_lin, out_lin, bias=bias, res=res, silu=True, precision="tf32x3")
        torch.testing.assert_close(out_lin, F.silu(res + F.linear(x, w_lin.float(), bias)), atol=3e-4, rtol=3e-4)

        w_qkv = torch.randn(3 * H * D, H * D, device=dev, dtype=torch.bfloat16)
        cos, sin = rotary(torch.arange(T, device=dev), torch.float32)
        kc = torch.zeros(B, H, T, D, device=dev, dtype=torch.float32)
        vc = torch.zeros_like(kc)
        q_out = torch.empty(B, H, D, device=dev)
        pos = torch.tensor([19], device=dev, dtype=torch.long)
        bf16w_qkv_rope_kv_write(x, w_qkv, cos.contiguous(), sin.contiguous(), kc, vc, q_out, pos, H, D, precision="tf32x3")
        q0, k0, v0 = F.linear(x, w_qkv.float()).view(B, 1, 3, H, D).permute(2, 0, 3, 1, 4).unbind(0)
        ph = (cos[19:20], sin[19:20])
        torch.testing.assert_close(q_out, rotate(q0, ph)[:, :, 0], atol=2e-4, rtol=2e-4)
        torch.testing.assert_close(kc[:, :, 19], rotate(k0, ph)[:, :, 0], atol=2e-4, rtol=2e-4)
        torch.testing.assert_close(vc[:, :, 19], v0[:, :, 0], atol=2e-4, rtol=2e-4)

        qkv_seq = torch.randn(4, T, 3 * H * D, device=dev)
        qs, ks, vs = qkv_rope_split(qkv_seq, cos.contiguous(), sin.contiguous(), H, D)
        qr, kr, vr = qkv_seq.view(4, T, 3, H, D).permute(2, 0, 3, 1, 4).unbind(0)
        torch.testing.assert_close(qs, rotate(qr, (cos, sin)), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(ks, rotate(kr, (cos, sin)), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(vs, vr, atol=0.0, rtol=0.0)

        up = torch.randn(4, T, 512, device=dev)
        g, v = up.chunk(2, dim=-1)
        torch.testing.assert_close(swiglu_split(up), F.silu(g) * v, atol=1e-5, rtol=1e-5)

    def test_multi_step_graph_and_load_mem_slice_match_eager(self):
        torch.manual_seed(55)
        dev = torch.device("cuda")
        model = MapPolicy(CONFIGS["test"]).to(dev).freeze_for_inference(decoder_bf16=True)
        params = Sampling(0.95, 0.04, 0.3, 0.2, -0.1, repeat_cost=1.7, rhythm_temperature=0.7,
                          rapid_cost=0.8, articulation=0.35)
        b = collate([generation_input(_synthetic_audio(), np.array([[28.0, 400.0, 4.0]]), 12, cap=2)])
        b = {k: v.to(dev) if isinstance(v, torch.Tensor) else v for k, v in b.items()}
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            mem = model.condition(b, model.encode(b))
        mem["articulation"] = torch.randn(1, mem["row"].size(1), 4, device=dev)
        eager = Sampler(model, 4, 80, 320, params, compiled=False, record_replay=False, dynamic_params=True)
        graphed = Sampler(model, 4, 80, 320, params, compiled=True, record_replay=False, dynamic_params=True)
        r_eager = eager.sample(b, mem, 777, item_params=params)
        r_graph = graphed.sample(b, mem, 777, item_params=params)
        self.assertTrue(torch.equal(r_eager["seq"], r_graph["seq"]))
        self.assertTrue(torch.equal(r_eager["truth"], r_graph["truth"]))

        # Verify load_mem_slice produces identical rollout to passing mem directly
        mem4 = {k: v.expand(4, *(-1 for _ in v.shape[1:])).contiguous() for k, v in mem.items()}
        beats = graphed.load_mem_slice(b["grid"], {k: v[:2] for k, v in mem4.items()}, 0, 2)
        graphed.load_mem_slice(b["grid"], {k: v[2:] for k, v in mem4.items()}, 2, 4)
        r_slice = graphed.sample(b, None, 777, item_params=params, beats=beats)
        self.assertTrue(torch.equal(r_graph["seq"], r_slice["seq"]))


if __name__ == "__main__":
    unittest.main()
