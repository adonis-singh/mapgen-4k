"""Fused Triton kernels for exact-FP32 autoregressive decoding on CUDA."""
from __future__ import annotations

import math

import torch
import triton
import triton.language as tl


@triton.jit
def _qkv_rope_split_kernel(
    QKV, Cos, Sin, Q_out, K_out, V_out,
    T,
    stride_qkv_b, stride_qkv_t,
    stride_qb, stride_qh, stride_qt,
    H: tl.constexpr, D: tl.constexpr, HALF_D: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    bh = tl.program_id(0)
    tb = tl.program_id(1)
    b = bh // H
    h = bh % H
    t_offs = tb * BLOCK_T + tl.arange(0, BLOCK_T)
    t_mask = t_offs < T
    half = tl.arange(0, HALF_D)

    c = tl.load(Cos + t_offs[:, None] * HALF_D + half[None, :], mask=t_mask[:, None], other=0.0).to(tl.float32)
    s = tl.load(Sin + t_offs[:, None] * HALF_D + half[None, :], mask=t_mask[:, None], other=0.0).to(tl.float32)

    base = QKV + b * stride_qkv_b + t_offs[:, None] * stride_qkv_t + h * D
    qa = tl.load(base + half[None, :], mask=t_mask[:, None], other=0.0).to(tl.float32)
    qb = tl.load(base + HALF_D + half[None, :], mask=t_mask[:, None], other=0.0).to(tl.float32)
    ka = tl.load(base + H * D + half[None, :], mask=t_mask[:, None], other=0.0).to(tl.float32)
    kb = tl.load(base + H * D + HALF_D + half[None, :], mask=t_mask[:, None], other=0.0).to(tl.float32)
    va = tl.load(base + 2 * H * D + half[None, :], mask=t_mask[:, None], other=0.0)
    vb = tl.load(base + 2 * H * D + HALF_D + half[None, :], mask=t_mask[:, None], other=0.0)

    out_off = b * stride_qb + h * stride_qh + t_offs[:, None] * stride_qt
    tl.store(Q_out + out_off + half[None, :], (qa * c - qb * s).to(Q_out.dtype.element_ty), mask=t_mask[:, None])
    tl.store(Q_out + out_off + HALF_D + half[None, :], (qa * s + qb * c).to(Q_out.dtype.element_ty), mask=t_mask[:, None])
    tl.store(K_out + out_off + half[None, :], (ka * c - kb * s).to(K_out.dtype.element_ty), mask=t_mask[:, None])
    tl.store(K_out + out_off + HALF_D + half[None, :], (ka * s + kb * c).to(K_out.dtype.element_ty), mask=t_mask[:, None])
    tl.store(V_out + out_off + half[None, :], va, mask=t_mask[:, None])
    tl.store(V_out + out_off + HALF_D + half[None, :], vb, mask=t_mask[:, None])


@triton.jit
def _swiglu_split_kernel(Up, Out, H, stride_u, stride_o, BLOCK_H: tl.constexpr):
    row = tl.program_id(0)
    hb = tl.program_id(1)
    offs = hb * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = offs < H
    u_ptr = Up + row * stride_u
    g = tl.load(u_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    v = tl.load(u_ptr + H + offs, mask=mask, other=0.0).to(tl.float32)
    y = (g * tl.sigmoid(g)) * v
    tl.store(Out + row * stride_o + offs, y.to(Out.dtype.element_ty), mask=mask)


def qkv_rope_split(qkv: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                   heads: int, head_dim: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, _ = qkv.shape
    q = torch.empty((B, heads, T, head_dim), device=qkv.device, dtype=qkv.dtype)
    k = torch.empty_like(q)
    v = torch.empty_like(q)
    bt = 16
    _qkv_rope_split_kernel[(B * heads, triton.cdiv(T, bt))](
        qkv, cos, sin, q, k, v, T,
        qkv.stride(0), qkv.stride(1), q.stride(0), q.stride(1), q.stride(2),
        H=heads, D=head_dim, HALF_D=head_dim // 2, BLOCK_T=bt, num_warps=4,
    )
    return q, k, v


def swiglu_split(up: torch.Tensor) -> torch.Tensor:
    *lead, two_h = up.shape
    h = two_h // 2
    u2 = up.reshape(-1, two_h)
    m = u2.shape[0]
    out = torch.empty((m, h), device=up.device, dtype=up.dtype)
    bh = 256
    _swiglu_split_kernel[(m, triton.cdiv(h, bh))](
        u2, out, h, u2.stride(0), out.stride(0), BLOCK_H=bh, num_warps=4,
    )
    return out.view(*lead, h)


@triton.jit
def _rmsnorm_kernel(
    X, W, Out,
    stride_x, stride_o,
    D: tl.constexpr, BLOCK_D: tl.constexpr, eps: tl.constexpr,
):
    b = tl.program_id(0)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    x = tl.load(X + b * stride_x + offs, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(W + offs, mask=mask, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) / D
    inv = tl.math.rsqrt(var + eps)
    tl.store(Out + b * stride_o + offs, x * inv * w, mask=mask)


@triton.jit
def _bf16w_qkv_rope_kv_kernel(
    A, W, Cos, Sin, K_cache, V_cache, Q_out, Pos,
    M, K,
    stride_am, stride_ak, stride_wn, stride_wk,
    stride_cb, stride_ch, stride_ct,
    stride_qb, stride_qh,
    H: tl.constexpr, D: tl.constexpr, HALF_D: tl.constexpr,
    PREC: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr,
):
    pid = tl.program_id(0)
    pid_m = tl.program_id(1)
    kind = pid // H
    h = pid % H
    offs_m = pid_m * BM + tl.arange(0, BM)
    mask_m = offs_m < M
    half = tl.arange(0, HALF_D)
    row_a = pid * D + half
    row_b = pid * D + HALF_D + half

    acc_a = tl.zeros((BM, HALF_D), dtype=tl.float32)
    acc_b = tl.zeros((BM, HALF_D), dtype=tl.float32)
    for k0 in range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        mask_k = offs_k < K
        a = tl.load(A + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak,
                    mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        wa = tl.load(W + row_a[:, None] * stride_wn + offs_k[None, :] * stride_wk,
                     mask=mask_k[None, :], other=0.0).to(tl.float32)
        wb = tl.load(W + row_b[:, None] * stride_wn + offs_k[None, :] * stride_wk,
                     mask=mask_k[None, :], other=0.0).to(tl.float32)
        acc_a += tl.dot(a, tl.trans(wa), input_precision=PREC)
        acc_b += tl.dot(a, tl.trans(wb), input_precision=PREC)

    pos = tl.load(Pos)
    if kind < 2:
        c = tl.load(Cos + pos * HALF_D + half).to(tl.float32)[None, :]
        s = tl.load(Sin + pos * HALF_D + half).to(tl.float32)[None, :]
        out_a = acc_a * c - acc_b * s
        out_b = acc_a * s + acc_b * c
    else:
        out_a = acc_a
        out_b = acc_b

    if kind == 0:
        q_ptr = Q_out + offs_m[:, None] * stride_qb + h * stride_qh
        tl.store(q_ptr + half[None, :], out_a, mask=mask_m[:, None])
        tl.store(q_ptr + HALF_D + half[None, :], out_b, mask=mask_m[:, None])
    elif kind == 1:
        kc_ptr = K_cache + offs_m[:, None] * stride_cb + h * stride_ch + pos * stride_ct
        tl.store(kc_ptr + half[None, :], out_a, mask=mask_m[:, None])
        tl.store(kc_ptr + HALF_D + half[None, :], out_b, mask=mask_m[:, None])
    else:
        vc_ptr = V_cache + offs_m[:, None] * stride_cb + h * stride_ch + pos * stride_ct
        tl.store(vc_ptr + half[None, :], out_a, mask=mask_m[:, None])
        tl.store(vc_ptr + HALF_D + half[None, :], out_b, mask=mask_m[:, None])


@triton.jit
def _rope_kv_write_kernel(
    QKV, Cos, Sin, K_cache, V_cache, Q_out, Pos,
    H: tl.constexpr, D: tl.constexpr, HALF_D: tl.constexpr,
    stride_qkv_b,
    stride_cb, stride_ch, stride_ct,
    stride_qb, stride_qh,
):
    bh = tl.program_id(0)
    b = bh // H
    h = bh % H
    pos = tl.load(Pos)
    half = tl.arange(0, HALF_D)
    c = tl.load(Cos + pos * HALF_D + half).to(tl.float32)
    s = tl.load(Sin + pos * HALF_D + half).to(tl.float32)

    q_base = QKV + b * stride_qkv_b + h * D
    k_base = q_base + H * D
    v_base = k_base + H * D

    qa = tl.load(q_base + half)
    qb = tl.load(q_base + HALF_D + half)
    ka = tl.load(k_base + half)
    kb = tl.load(k_base + HALF_D + half)
    va = tl.load(v_base + half)
    vb = tl.load(v_base + HALF_D + half)

    qo = Q_out + b * stride_qb + h * stride_qh
    tl.store(qo + half, qa * c - qb * s)
    tl.store(qo + HALF_D + half, qa * s + qb * c)

    kc = K_cache + b * stride_cb + h * stride_ch + pos * stride_ct
    vc = V_cache + b * stride_cb + h * stride_ch + pos * stride_ct
    tl.store(kc + half, ka * c - kb * s)
    tl.store(kc + HALF_D + half, ka * s + kb * c)
    tl.store(vc + half, va)
    tl.store(vc + HALF_D + half, vb)


@triton.jit
def _flash_decode_stage1_kernel(
    Q, K, V, Pos,
    Mid_O, Mid_LSE,
    H: tl.constexpr,
    stride_qb, stride_qh,
    stride_kb, stride_kh, stride_kt,
    stride_vb, stride_vh, stride_vt,
    stride_ob, stride_oh, stride_os,
    stride_lb, stride_lh, stride_ls,
    scale_log2,
    NUM_SPLITS: tl.constexpr,
    BLOCK_T: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    bh = tl.program_id(0)
    split_id = tl.program_id(1)
    b = bh // H
    h = bh % H

    seq_len = tl.load(Pos) + 1
    num_blocks = (seq_len + BLOCK_T - 1) // BLOCK_T
    blocks_per_split = (num_blocks + NUM_SPLITS - 1) // NUM_SPLITS
    start_block = split_id * blocks_per_split
    end_block = tl.minimum(start_block + blocks_per_split, num_blocks)

    d_offs = tl.arange(0, HEAD_DIM)
    if start_block >= end_block:
        tl.store(Mid_LSE + b * stride_lb + h * stride_lh + split_id * stride_ls, float("-inf"))
        tl.store(Mid_O + b * stride_ob + h * stride_oh + split_id * stride_os + d_offs,
                 tl.zeros([HEAD_DIM], dtype=tl.float32))
        return

    q = tl.load(Q + b * stride_qb + h * stride_qh + d_offs) * scale_log2
    m_i = float("-inf")
    l_i = 0.0
    acc = tl.zeros([HEAD_DIM], dtype=tl.float32)
    k_base = K + b * stride_kb + h * stride_kh
    v_base = V + b * stride_vb + h * stride_vh

    for blk in range(start_block, end_block):
        t_offs = blk * BLOCK_T + tl.arange(0, BLOCK_T)
        t_mask = t_offs < seq_len
        k = tl.load(k_base + t_offs[:, None] * stride_kt + d_offs[None, :],
                    mask=t_mask[:, None], other=0.0).to(tl.float32)
        qk = tl.sum(k * q[None, :], axis=1)
        qk = tl.where(t_mask, qk, float("-inf"))
        m_ij = tl.max(qk, axis=0)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.math.exp2(m_i - m_new)
        p = tl.math.exp2(qk - m_new)
        l_i = l_i * alpha + tl.sum(p, axis=0)
        v = tl.load(v_base + t_offs[:, None] * stride_vt + d_offs[None, :],
                    mask=t_mask[:, None], other=0.0).to(tl.float32)
        acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
        m_i = m_new

    acc = acc / l_i
    lse = m_i + tl.math.log2(l_i)
    tl.store(Mid_LSE + b * stride_lb + h * stride_lh + split_id * stride_ls, lse)
    tl.store(Mid_O + b * stride_ob + h * stride_oh + split_id * stride_os + d_offs, acc)


@triton.jit
def _flash_decode_stage2_kernel(
    Mid_O, Mid_LSE, Out,
    H: tl.constexpr,
    stride_ob, stride_oh, stride_os,
    stride_lb, stride_lh, stride_ls,
    stride_outb, stride_outh,
    NUM_SPLITS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    bh = tl.program_id(0)
    b = bh // H
    h = bh % H
    s_offs = tl.arange(0, NUM_SPLITS)
    d_offs = tl.arange(0, HEAD_DIM)
    lse = tl.load(Mid_LSE + b * stride_lb + h * stride_lh + s_offs * stride_ls)
    m = tl.max(lse, axis=0)
    w = tl.math.exp2(lse - m)
    w = w / tl.sum(w, axis=0)
    o = tl.load(Mid_O + b * stride_ob + h * stride_oh + s_offs[:, None] * stride_os + d_offs[None, :])
    out = tl.sum(w[:, None] * o, axis=0)
    tl.store(Out + b * stride_outb + h * stride_outh + d_offs, out)


@triton.jit
def _bf16w_linear_kernel(
    A, W, Bias, Res, Out,
    M, N, K,
    stride_am, stride_ak,
    stride_wn, stride_wk,
    stride_rm, stride_rn,
    stride_om, stride_on,
    HAS_BIAS: tl.constexpr,
    HAS_RES: tl.constexpr,
    DO_SILU: tl.constexpr,
    PREC: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_m = offs_m < M
    mask_n = offs_n < N
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        mask_k = offs_k < K
        a = tl.load(A + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak,
                    mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        w = tl.load(W + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk,
                    mask=mask_n[:, None] & mask_k[None, :], other=0.0).to(tl.float32)
        acc += tl.dot(a, tl.trans(w), input_precision=PREC)
    if HAS_BIAS:
        acc += tl.load(Bias + offs_n, mask=mask_n, other=0.0).to(tl.float32)[None, :]
    if HAS_RES:
        acc += tl.load(Res + offs_m[:, None] * stride_rm + offs_n[None, :] * stride_rn,
                       mask=mask_m[:, None] & mask_n[None, :], other=0.0)
    if DO_SILU:
        acc = acc * tl.sigmoid(acc)
    tl.store(Out + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on,
             acc, mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _bf16w_swiglu_kernel(
    A, W, Out,
    M, H, K,
    stride_am, stride_ak,
    stride_wn, stride_wk,
    stride_om, stride_on,
    PREC: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_m = offs_m < M
    mask_n = offs_n < H
    acc_g = tl.zeros((BM, BN), dtype=tl.float32)
    acc_v = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        mask_k = offs_k < K
        a = tl.load(A + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak,
                    mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        wg = tl.load(W + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk,
                     mask=mask_n[:, None] & mask_k[None, :], other=0.0).to(tl.float32)
        wv = tl.load(W + (H + offs_n)[:, None] * stride_wn + offs_k[None, :] * stride_wk,
                     mask=mask_n[:, None] & mask_k[None, :], other=0.0).to(tl.float32)
        acc_g += tl.dot(a, tl.trans(wg), input_precision=PREC)
        acc_v += tl.dot(a, tl.trans(wv), input_precision=PREC)
    out = (acc_g * tl.sigmoid(acc_g)) * acc_v
    tl.store(Out + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on,
             out, mask=mask_m[:, None] & mask_n[None, :])


def rmsnorm(x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    B, D = x.shape
    _rmsnorm_kernel[(B,)](
        x, weight, out, x.stride(0), out.stride(0),
        D=D, BLOCK_D=triton.next_power_of_2(D), eps=eps, num_warps=4,
    )
    return out


def bf16w_qkv_rope_kv_write(
    x: torch.Tensor, weight: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
    k_cache: torch.Tensor, v_cache: torch.Tensor, q_out: torch.Tensor,
    pos: torch.Tensor, heads: int, head_dim: int,
    *, precision: str = "tf32x3",
) -> None:
    M, K = x.shape
    _bf16w_qkv_rope_kv_kernel[(3 * heads, triton.cdiv(M, 16))](
        x, weight, cos, sin, k_cache, v_cache, q_out, pos,
        M, K,
        x.stride(0), x.stride(1), weight.stride(0), weight.stride(1),
        k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
        q_out.stride(0), q_out.stride(1),
        H=heads, D=head_dim, HALF_D=head_dim // 2,
        PREC=precision, BM=16, BK=64, num_warps=4, num_stages=3,
    )


def rope_kv_write(qkv: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                  k_cache: torch.Tensor, v_cache: torch.Tensor, q_out: torch.Tensor,
                  pos: torch.Tensor, heads: int, head_dim: int) -> None:
    B = qkv.shape[0]
    _rope_kv_write_kernel[(B * heads,)](
        qkv, cos, sin, k_cache, v_cache, q_out, pos,
        H=heads, D=head_dim, HALF_D=head_dim // 2,
        stride_qkv_b=qkv.stride(0),
        stride_cb=k_cache.stride(0), stride_ch=k_cache.stride(1), stride_ct=k_cache.stride(2),
        stride_qb=q_out.stride(0), stride_qh=q_out.stride(1),
        num_warps=2,
    )


def flash_decode(q: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor,
                 pos: torch.Tensor, mid_o: torch.Tensor, mid_lse: torch.Tensor,
                 out: torch.Tensor, num_splits: int = 8, block_t: int = 32) -> None:
    B, H, D = q.shape
    scale_log2 = (1.0 / math.sqrt(D)) * 1.4426950408889634
    _flash_decode_stage1_kernel[(B * H, num_splits)](
        q, k_cache, v_cache, pos, mid_o, mid_lse, H,
        q.stride(0), q.stride(1),
        k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
        v_cache.stride(0), v_cache.stride(1), v_cache.stride(2),
        mid_o.stride(0), mid_o.stride(1), mid_o.stride(2),
        mid_lse.stride(0), mid_lse.stride(1), mid_lse.stride(2),
        scale_log2, NUM_SPLITS=num_splits, BLOCK_T=block_t, HEAD_DIM=D,
        num_warps=4, num_stages=2,
    )
    _flash_decode_stage2_kernel[(B * H,)](
        mid_o, mid_lse, out, H,
        mid_o.stride(0), mid_o.stride(1), mid_o.stride(2),
        mid_lse.stride(0), mid_lse.stride(1), mid_lse.stride(2),
        out.stride(0), D,
        NUM_SPLITS=num_splits, HEAD_DIM=D, num_warps=2,
    )


def bf16w_linear(x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor,
                 bias: torch.Tensor | None = None, res: torch.Tensor | None = None,
                 *, silu: bool = False, precision: str = "tf32x3") -> torch.Tensor:
    M, K = x.shape
    N = weight.shape[0]
    BN = 32
    BK = 128 if (precision == "tf32" and K >= 1024) else 64
    _bf16w_linear_kernel[(triton.cdiv(N, BN), triton.cdiv(M, 16))](
        x, weight,
        bias if bias is not None else x,
        res if res is not None else x,
        out,
        M, N, K,
        x.stride(0), x.stride(1),
        weight.stride(0), weight.stride(1),
        res.stride(0) if res is not None else 0, res.stride(1) if res is not None else 0,
        out.stride(0), out.stride(1),
        HAS_BIAS=bias is not None, HAS_RES=res is not None, DO_SILU=silu,
        PREC=precision, BM=16, BN=BN, BK=BK, num_warps=4, num_stages=3,
    )
    return out


@triton.jit
def _history_prep_kernel(
    Prev, Down, Ready, Last, Clock, Detail, Beat,
    PhaseW, GapW, ActionW,
    OutLocalState, OutSum,
    stride_clk, stride_det_b, stride_det_t, stride_beat_b, stride_beat_t,
    stride_pw, stride_gw, stride_aw,
    stride_ls, stride_sum,
    max_ticks, max_sub, max_beats,
    LOCAL_DIM: tl.constexpr, DEC_DIM: tl.constexpr,
    BLOCK_L: tl.constexpr, BLOCK_D: tl.constexpr,
):
    b = tl.program_id(0)
    tick = tl.load(Prev + b * 3 + 0)
    dt = tl.load(Prev + b * 3 + 1)
    token = tl.load(Prev + b * 3 + 2)
    t = tl.maximum(tick, 0)
    t_c = tl.minimum(t, max_ticks - 1)
    at = tl.load(Clock + b * stride_clk + t_c)
    last = tl.load(Last + b)

    # 1. Gather detail[b, t // 4] into OutLocalState[b, :LOCAL_DIM]
    sub_idx = tl.minimum(t // 4, max_sub - 1)
    l_offs = tl.arange(0, BLOCK_L)
    l_mask = l_offs < LOCAL_DIM
    det = tl.load(Detail + b * stride_det_b + sub_idx * stride_det_t + l_offs, mask=l_mask, other=0.0).to(tl.float32)
    ls_ptr = OutLocalState + b * stride_ls
    tl.store(ls_ptr + l_offs, det, mask=l_mask)

    # 2. Compute 13 state_features into OutLocalState[b, LOCAL_DIM:LOCAL_DIM+13]
    for lane in tl.static_range(0, 4):
        d_l = (tl.load(Down + b * 4 + lane) != 0).to(tl.float32)
        r_l = tl.load(Ready + b * 4 + lane)
        el = tl.minimum(tl.maximum(at - r_l, -1000.0), 2000.0)
        tl.store(ls_ptr + LOCAL_DIM + lane, d_l)
        tl.store(ls_ptr + LOCAL_DIM + 4 + lane, el / 500.0)
        tl.store(ls_ptr + LOCAL_DIM + 8 + lane, (el >= 0.0).to(tl.float32))
    gap_l = tl.minimum(tl.maximum(at - last, 0.0), 3000.0) / 100.0
    tl.store(ls_ptr + LOCAL_DIM + 12, tl.log(1.0 + gap_l))

    # 3. Sum phase[tick % 48] + gap[dt] + action[token] + beat[b, t // 48]
    # Note: Python modulo tick % 48 is always in [0, 47] even when tick == -1 (-1 % 48 == 47).
    ph = tick - (tick // 48) * 48
    ph = tl.where(ph < 0, ph + 48, ph)
    bt = tl.minimum(t // 48, max_beats - 1)
    d_offs = tl.arange(0, BLOCK_D)
    d_mask = d_offs < DEC_DIM
    val = (tl.load(PhaseW + ph * stride_pw + d_offs, mask=d_mask, other=0.0)
           + tl.load(GapW + dt * stride_gw + d_offs, mask=d_mask, other=0.0)
           + tl.load(ActionW + token * stride_aw + d_offs, mask=d_mask, other=0.0)
           + tl.load(Beat + b * stride_beat_b + bt * stride_beat_t + d_offs, mask=d_mask, other=0.0).to(tl.float32))
    tl.store(OutSum + b * stride_sum + d_offs, val, mask=d_mask)


@triton.jit
def _action_prep_kernel(
    H_in, Tick, Delta, Now, Down, Ready, Last, Detail, Beat, Recall, GridTokens, Motif,
    PhaseW, GapW, ActionW, Mirror,
    OutLocalState, OutRecall, OutSum,
    stride_h, stride_det_b, stride_det_t, stride_beat_b, stride_beat_t,
    stride_rec_b, stride_grid_b, stride_mot_b, stride_mot_t,
    stride_pw, stride_gw, stride_aw,
    stride_ls, stride_ro, stride_sum,
    max_ticks, max_sub, max_beats,
    LOCAL_DIM: tl.constexpr, DEC_DIM: tl.constexpr,
    BLOCK_L: tl.constexpr, BLOCK_D: tl.constexpr,
):
    b = tl.program_id(0)
    tick = tl.maximum(tl.load(Tick + b), 0)
    dt = tl.load(Delta + b)
    now = tl.load(Now + b)
    last = tl.load(Last + b)

    beat = tl.minimum(tick // 48, max_beats - 1)
    phase = tick - (tick // 48) * 48
    sub_idx = tl.minimum(tick // 4, max_sub - 1)

    # 1. Gather detail + 13 state features
    l_offs = tl.arange(0, BLOCK_L)
    l_mask = l_offs < LOCAL_DIM
    det = tl.load(Detail + b * stride_det_b + sub_idx * stride_det_t + l_offs, mask=l_mask, other=0.0).to(tl.float32)
    ls_ptr = OutLocalState + b * stride_ls
    tl.store(ls_ptr + l_offs, det, mask=l_mask)

    for lane in tl.static_range(0, 4):
        d_l = (tl.load(Down + b * 4 + lane) != 0).to(tl.float32)
        r_l = tl.load(Ready + b * 4 + lane)
        el = tl.minimum(tl.maximum(now - r_l, -1000.0), 2000.0)
        tl.store(ls_ptr + LOCAL_DIM + lane, d_l)
        tl.store(ls_ptr + LOCAL_DIM + 4 + lane, el / 500.0)
        tl.store(ls_ptr + LOCAL_DIM + 8 + lane, (el >= 0.0).to(tl.float32))
    gap_l = tl.minimum(tl.maximum(now - last, 0.0), 3000.0) / 100.0
    tl.store(ls_ptr + LOCAL_DIM + 12, tl.log(1.0 + gap_l))

    # 2. Motif recall embedding
    past = tl.load(Recall + b * stride_rec_b + beat)
    key = tl.maximum(tl.minimum(past * 48 + phase, max_ticks - 1), 0)
    gt = tl.load(GridTokens + b * stride_grid_b + key)
    rem = tl.where(past >= 0, gt, 256)
    rem_c = tl.minimum(rem, 255)
    flip = tl.load(Mirror + rem_c)

    mp = Motif + b * stride_mot_b + beat * stride_mot_t
    m0 = tl.load(mp + 0)
    m1 = tl.load(mp + 1)
    m2 = tl.load(mp + 2)
    m3 = tl.load(mp + 3)
    m_max = tl.maximum(tl.maximum(m0, m1), tl.maximum(m2, m3))
    e0 = tl.exp(m0 - m_max)
    e1 = tl.exp(m1 - m_max)
    e2 = tl.exp(m2 - m_max)
    e3 = tl.exp(m3 - m_max)
    inv_sum = 1.0 / (e0 + e1 + e2 + e3)
    w0 = e0 * inv_sum
    w1 = e1 * inv_sum

    d_offs = tl.arange(0, BLOCK_D)
    d_mask = d_offs < DEC_DIM
    rec_emb = (tl.load(ActionW + rem * stride_aw + d_offs, mask=d_mask, other=0.0) * w0
               + tl.load(ActionW + flip * stride_aw + d_offs, mask=d_mask, other=0.0) * w1)
    tl.store(OutRecall + b * stride_ro + d_offs, rec_emb, mask=d_mask)

    base = (tl.load(H_in + b * stride_h + d_offs, mask=d_mask, other=0.0)
            + tl.load(GapW + dt * stride_gw + d_offs, mask=d_mask, other=0.0)
            + tl.load(PhaseW + phase * stride_pw + d_offs, mask=d_mask, other=0.0)
            + tl.load(Beat + b * stride_beat_b + beat * stride_beat_t + d_offs, mask=d_mask, other=0.0).to(tl.float32))
    tl.store(OutSum + b * stride_sum + d_offs, base, mask=d_mask)


def history_prep(prev, down, ready, last, clock, detail, beat, phase_w, gap_w, action_w,
                 out_ls, out_sum) -> None:
    B = prev.shape[0]
    local_dim = detail.shape[2]
    dec_dim = beat.shape[2]
    block_l = triton.next_power_of_2(local_dim)
    block_d = triton.next_power_of_2(dec_dim)
    _history_prep_kernel[(B,)](
        prev, down, ready, last, clock, detail, beat,
        phase_w, gap_w, action_w, out_ls, out_sum,
        clock.stride(0), detail.stride(0), detail.stride(1), beat.stride(0), beat.stride(1),
        phase_w.stride(0), gap_w.stride(0), action_w.stride(0),
        out_ls.stride(0), out_sum.stride(0),
        clock.shape[1], detail.shape[1], beat.shape[1],
        LOCAL_DIM=local_dim, DEC_DIM=dec_dim, BLOCK_L=block_l, BLOCK_D=block_d, num_warps=4,
    )


def action_prep(h, tick, delta, now, down, ready, last, detail, beat, recall, grid_tokens, motif,
                phase_w, gap_w, action_w, mirror, out_ls, out_rec, out_sum) -> None:
    B = h.shape[0]
    local_dim = detail.shape[2]
    dec_dim = beat.shape[2]
    block_l = triton.next_power_of_2(local_dim)
    block_d = triton.next_power_of_2(dec_dim)
    _action_prep_kernel[(B,)](
        h, tick, delta, now, down, ready, last, detail, beat, recall, grid_tokens, motif,
        phase_w, gap_w, action_w, mirror, out_ls, out_rec, out_sum,
        h.stride(0), detail.stride(0), detail.stride(1), beat.stride(0), beat.stride(1),
        recall.stride(0), grid_tokens.stride(0), motif.stride(0), motif.stride(1),
        phase_w.stride(0), gap_w.stride(0), action_w.stride(0),
        out_ls.stride(0), out_rec.stride(0), out_sum.stride(0),
        grid_tokens.shape[1], detail.shape[1], beat.shape[1],
        LOCAL_DIM=local_dim, DEC_DIM=dec_dim, BLOCK_L=block_l, BLOCK_D=block_d, num_warps=4,
    )


def bf16w_swiglu(x: torch.Tensor, weight_up: torch.Tensor, out: torch.Tensor,
                 *, precision: str = "tf32x3") -> torch.Tensor:
    M, K = x.shape
    H = weight_up.shape[0] // 2
    BN, BK = 32, 64
    _bf16w_swiglu_kernel[(triton.cdiv(H, BN), triton.cdiv(M, 16))](
        x, weight_up, out,
        M, H, K,
        x.stride(0), x.stride(1),
        weight_up.stride(0), weight_up.stride(1),
        out.stride(0), out.stride(1),
        PREC=precision, BM=16, BN=BN, BK=BK, num_warps=4, num_stages=3,
    )
    return out


@triton.jit
def _sample_delta_kernel(
    Raw, Row, Clock, Prev, Down, Ready, Last, End, Deadline, LastEvent, Chain, Stopped,
    Noise, Pos, DeltaBias, Capacity, Deadlines, RapidCost, RhythmTemp,
    OutDelta, OutTick, OutNow,
    stride_raw, stride_row, stride_clk, stride_dl, stride_cap, stride_nb, stride_nt,
    max_ticks,
    temperature, density_bias, log_min_p,
    EDITING: tl.constexpr,
    HAS_MIN_P: tl.constexpr,
):
    b = tl.program_id(0)
    pos = tl.load(Pos)
    past = tl.load(Prev + b * 3)
    end = tl.load(End + b)
    last = tl.load(Last + b)
    last_ev = tl.load(LastEvent + b)
    last_ev_c = tl.maximum(tl.minimum(last_ev, max_ticks - 1), 0)
    horizon = tl.load(Deadline + b * stride_dl + last_ev_c)
    chain = tl.load(Chain + b)
    stopped = tl.load(Stopped + b) != 0

    d0 = tl.load(Down + b * 4 + 0) != 0
    d1 = tl.load(Down + b * 4 + 1) != 0
    d2 = tl.load(Down + b * 4 + 2) != 0
    d3 = tl.load(Down + b * 4 + 3) != 0
    r0 = tl.load(Ready + b * 4 + 0)
    r1 = tl.load(Ready + b * 4 + 1)
    r2 = tl.load(Ready + b * 4 + 2)
    r3 = tl.load(Ready + b * 4 + 3)

    any_down = d0 | d1 | d2 | d3
    ready_min = tl.minimum(tl.minimum(r0, r1), tl.minimum(r2, r3))
    earliest = tl.maximum(last + 24.0, ready_min)
    FAR = 1000000000.0
    ar0 = tl.where(d0, r0, -FAR)
    ar1 = tl.where(d1, r1, -FAR)
    ar2 = tl.where(d2, r2, -FAR)
    ar3 = tl.where(d3, r3, -FAR)
    all_ready = tl.maximum(tl.maximum(ar0, ar1), tl.maximum(ar2, ar3))

    end_m1 = tl.maximum(tl.minimum(end - 1, max_ticks - 1), 0)
    final_t = tl.load(Clock + b * stride_clk + end_m1)

    j = tl.arange(0, 256)
    is_step = j < 192
    cand = past + (j + 1)
    cand_c = tl.maximum(tl.minimum(cand, max_ticks - 1), 0)
    times = tl.load(Clock + b * stride_clk + cand_c, mask=is_step, other=0.0)

    valid = is_step & (cand < end) & (times >= earliest) & ((times + 24.0 <= final_t) | (times >= all_ready))
    remaining = end - 1 - past
    skip = remaining > 192

    if EDITING:
        dl0 = tl.load(Deadlines + b * 4 + 0)
        dl1 = tl.load(Deadlines + b * 4 + 1)
        dl2 = tl.load(Deadlines + b * 4 + 2)
        dl3 = tl.load(Deadlines + b * 4 + 3)
        due = tl.minimum(tl.minimum(tl.where(d0, dl0, FAR), tl.where(d1, dl1, FAR)),
                         tl.minimum(tl.where(d2, dl2, FAR), tl.where(d3, dl3, FAR)))
        f0 = (times >= r0) & (times <= dl0)
        f1 = (times >= r1) & (times <= dl1)
        f2 = (times >= r2) & (times <= dl2)
        f3 = (times >= r3) & (times <= dl3)
        m0 = d0 & (times + 24.0 > dl0)
        m1 = d1 & (times + 24.0 > dl1)
        m2 = d2 & (times + 24.0 > dl2)
        m3 = d3 & (times + 24.0 > dl3)
        any_free = f0 | f1 | f2 | f3
        all_ok = ((~m0) | f0) & ((~m1) | f1) & ((~m2) | f2) & ((~m3) | f3)
        cap_j = tl.load(Capacity + b * stride_cap + cand_c, mask=is_step, other=0)
        valid = valid & any_free & all_ok & (times <= due) & (cap_j > 0)
        t_last_c = tl.maximum(tl.minimum(past + 192, max_ticks - 1), 0)
        t_last = tl.load(Clock + b * stride_clk + t_last_c)
        skip = skip & (t_last < due)

    stop = (~skip) & (~any_down)
    allowed = tl.where(is_step, valid, tl.where(j == 192, skip, tl.where(j == 193, stop, False)))

    within = tl.where(is_step, cand <= horizon,
                      tl.where(j == 192, past + 192 < horizon,
                               tl.where(j == 193, end - 1 <= horizon, False)))
    restrict = tl.max((allowed & within).to(tl.int32), axis=0) != 0
    allowed = allowed & (within | (~restrict))

    raw_j = tl.load(Raw + b * stride_raw + j, mask=j < 194, other=0.0)
    rhythm_j = tl.load(Row + b * stride_row + cand_c, mask=is_step, other=0.0)
    rc = tl.load(RapidCost + b)
    cost = tl.where(chain >= 2.0, 4.82, 0.32)
    cost += tl.maximum(0., 90. - (times - last)) * .25
    rhythm_j = tl.where(is_step & (times - last < 130.0), rhythm_j - rc * cost, rhythm_j)
    db_j = tl.load(DeltaBias + j, mask=j < 194, other=0.0)
    rt = tl.load(RhythmTemp + b)
    scores = (raw_j + rhythm_j + density_bias * db_j) / (temperature * rt)
    scores = tl.where(allowed, scores, -1e9)
    if HAS_MIN_P:
        max_s = tl.max(tl.where(j < 194, scores, -1e9), axis=0)
        scores = tl.where(scores < max_s + log_min_p, -1e9, scores)

    noise_j = tl.load(Noise + b * stride_nb + pos * stride_nt + j, mask=j < 194, other=-1e30)
    noisy = tl.where(j < 194, scores + noise_j, -1e30)
    delta = tl.argmax(noisy, axis=0).to(tl.int64)
    delta = tl.where(stopped, 193, delta)
    step_inc = tl.minimum(delta + 1, 192)
    tick = tl.where(delta == 193, past, past + step_inc)
    tick_c = tl.maximum(tl.minimum(tick, max_ticks - 1), 0)
    now = tl.load(Clock + b * stride_clk + tick_c)

    tl.store(OutDelta + b, delta)
    tl.store(OutTick + b, tick)
    tl.store(OutNow + b, now)


@triton.jit
def _sample_token_advance_kernel(
    Logits, Delta, Tick, Now, Clock, End, Cap, Capacity, Deadlines,
    Down, Ready, Last, Prior, Strike, Chain, Stopped,
    Cue, Noise, Pos,
    RepeatCost, RapidCost, ArtWeight,
    Seq, Valid, Grid, LastEvent, Prev,
    stride_log, stride_clk, stride_cap, stride_cue_b, stride_cue_t,
    stride_nb, stride_nt, stride_seq_b, stride_seq_t, stride_val_b, stride_grid_b,
    max_ticks,
    temperature, hold_bias, chord_bias, log_min_p,
    EDITING: tl.constexpr,
    HAS_MIN_P: tl.constexpr,
):
    b = tl.program_id(0)
    pos = tl.load(Pos)
    delta = tl.load(Delta + b)
    tick = tl.load(Tick + b)
    now = tl.load(Now + b)
    end = tl.load(End + b)
    old_last = tl.load(Last + b)
    old_stopped = tl.load(Stopped + b) != 0
    old_chain = tl.load(Chain + b)
    old_last_ev = tl.load(LastEvent + b)

    d0 = tl.load(Down + b * 4 + 0) != 0
    d1 = tl.load(Down + b * 4 + 1) != 0
    d2 = tl.load(Down + b * 4 + 2) != 0
    d3 = tl.load(Down + b * 4 + 3) != 0
    r0 = tl.load(Ready + b * 4 + 0)
    r1 = tl.load(Ready + b * 4 + 1)
    r2 = tl.load(Ready + b * 4 + 2)
    r3 = tl.load(Ready + b * 4 + 3)
    p0 = tl.load(Prior + b * 4 + 0)
    p1 = tl.load(Prior + b * 4 + 1)
    p2 = tl.load(Prior + b * 4 + 2)
    p3 = tl.load(Prior + b * 4 + 3)
    s0 = tl.load(Strike + b * 4 + 0)
    s1 = tl.load(Strike + b * 4 + 1)
    s2 = tl.load(Strike + b * 4 + 2)
    s3 = tl.load(Strike + b * 4 + 3)

    tick_c = tl.maximum(tl.minimum(tick, max_ticks - 1), 0)
    if EDITING:
        cap_val = tl.load(Capacity + b * stride_cap + tick_c)
        dl0 = tl.load(Deadlines + b * 4 + 0)
        dl1 = tl.load(Deadlines + b * 4 + 1)
        dl2 = tl.load(Deadlines + b * 4 + 2)
        dl3 = tl.load(Deadlines + b * 4 + 3)
    else:
        cap_val = tl.load(Cap + b)
        end_m1 = tl.maximum(tl.minimum(end - 1, max_ticks - 1), 0)
        fin = tl.load(Clock + b * stride_clk + end_m1)
        dl0 = fin
        dl1 = fin
        dl2 = fin
        dl3 = fin

    rl0 = (now >= r0) & (now <= dl0)
    rl1 = (now >= r1) & (now <= dl1)
    rl2 = (now >= r2) & (now <= dl2)
    rl3 = (now >= r3) & (now <= dl3)

    free_bits = ((rl0 & (~d0)).to(tl.int32)
                 + 2 * (rl1 & (~d1)).to(tl.int32)
                 + 4 * (rl2 & (~d2)).to(tl.int32)
                 + 8 * (rl3 & (~d3)).to(tl.int32))
    rel_bits = ((rl0 & d0).to(tl.int32)
                + 2 * (rl1 & d1).to(tl.int32)
                + 4 * (rl2 & d2).to(tl.int32)
                + 8 * (rl3 & d3).to(tl.int32))
    must_bits = ((d0 & (now + 24.0 > dl0)).to(tl.int32)
                 + 2 * (d1 & (now + 24.0 > dl1)).to(tl.int32)
                 + 4 * (d2 & (now + 24.0 > dl2)).to(tl.int32)
                 + 8 * (d3 & (now + 24.0 > dl3)).to(tl.int32))
    hold_ok = ((now + 85.0 <= dl0).to(tl.int32)
               + 2 * (now + 85.0 <= dl1).to(tl.int32)
               + 4 * (now + 85.0 <= dl2).to(tl.int32)
               + 8 * (now + 85.0 <= dl3).to(tl.int32))

    tok = tl.arange(0, 256)
    a0 = tok & 3
    a1 = (tok >> 2) & 3
    a2 = (tok >> 4) & 3
    a3 = (tok >> 6) & 3
    pr0 = (a0 == 1) | (a0 == 2)
    pr1 = (a1 == 1) | (a1 == 2)
    pr2 = (a2 == 1) | (a2 == 2)
    pr3 = (a3 == 1) | (a3 == 2)
    press_m = pr0.to(tl.int32) + 2 * pr1.to(tl.int32) + 4 * pr2.to(tl.int32) + 8 * pr3.to(tl.int32)
    hold_m = (a0 == 2).to(tl.int32) + 2 * (a1 == 2).to(tl.int32) + 4 * (a2 == 2).to(tl.int32) + 8 * (a3 == 2).to(tl.int32)
    rel_m = (a0 == 3).to(tl.int32) + 2 * (a1 == 3).to(tl.int32) + 4 * (a2 == 3).to(tl.int32) + 8 * (a3 == 3).to(tl.int32)
    chord = pr0.to(tl.int32) + pr1.to(tl.int32) + pr2.to(tl.int32) + pr3.to(tl.int32)

    valid = (((press_m & (~free_bits)) == 0)
             & ((rel_m & (~rel_bits)) == 0)
             & ((rel_m & must_bits) == must_bits)
             & ((hold_m & (~hold_ok)) == 0)
             & (chord <= cap_val)
             & ((rel_m | press_m) != 0))
    allowed = tl.where(delta < 192, valid, tok == 0)

    scores = tl.load(Logits + b * stride_log + tok)
    scores = scores + hold_bias * (hold_m != 0).to(tl.float32) + chord_bias * (chord > 1).to(tl.float32)

    rep = tl.load(RepeatCost + b)
    rc = tl.load(RapidCost + b)
    ru0 = (now - r0 < 96.0).to(tl.float32) + 5.0 * rc * (now - p0 < 420.0).to(tl.float32)
    ru1 = (now - r1 < 96.0).to(tl.float32) + 5.0 * rc * (now - p1 < 420.0).to(tl.float32)
    ru2 = (now - r2 < 96.0).to(tl.float32) + 5.0 * rc * (now - p2 < 420.0).to(tl.float32)
    ru3 = (now - r3 < 96.0).to(tl.float32) + 5.0 * rc * (now - p3 < 420.0).to(tl.float32)
    pen = (pr0.to(tl.float32) * ru0 + pr1.to(tl.float32) * ru1
           + pr2.to(tl.float32) * ru2 + pr3.to(tl.float32) * ru3)
    scores = scores - rep * pen

    art = tl.load(ArtWeight + b)
    cue_ptr = Cue + b * stride_cue_b + tick_c * stride_cue_t
    c0 = tl.load(cue_ptr + 0)
    c1 = tl.load(cue_ptr + 1)
    c2 = tl.load(cue_ptr + 2)
    c3 = tl.load(cue_ptr + 3)
    masked = tl.where(allowed, scores, -1e9)
    m_s = tl.max(masked, axis=0)
    ex = tl.exp(masked - m_s)
    mass = ex / tl.sum(ex, axis=0)
    prob_chord = tl.sum(tl.where(chord > 1, mass, 0.0), axis=0)
    pc = tl.minimum(tl.maximum(prob_chord, 0.001), 0.999)
    logit_p = tl.log(pc / (1.0 - pc))
    jump = tl.minimum(tl.maximum(c1 - logit_p, -4.0), 4.0)
    adj0 = tl.minimum(tl.maximum(c0, -3.0), 3.0)
    adj1 = tl.minimum(tl.maximum(0.13 * jump, -3.0), 3.0)
    scores = (scores
              + tl.where(hold_m != 0, art * c2 * adj0, 0.0)
              + tl.where(chord > 1, art * c3 * adj1, 0.0))

    scores = scores / temperature
    scores = tl.where(allowed, scores, -1e9)
    if HAS_MIN_P:
        ms2 = tl.max(scores, axis=0)
        scores = tl.where(scores < ms2 + log_min_p, -1e9, scores)

    noise = tl.load(Noise + b * stride_nb + pos * stride_nt + 194 + tok)
    token = tl.argmax(scores + noise, axis=0).to(tl.int64)

    # Advance finger states and persist rollout outputs
    stamp = tl.where(delta < 192, now.to(tl.int64), -1)
    seq_ptr = Seq + b * stride_seq_b + pos * stride_seq_t
    tl.store(seq_ptr + 0, tick)
    tl.store(seq_ptr + 1, delta)
    tl.store(seq_ptr + 2, token)
    tl.store(seq_ptr + 3, stamp)
    tl.store(Valid + b * stride_val_b + pos, (~old_stopped).to(tl.int8))

    t32 = token.to(tl.int32)
    ca0 = t32 & 3
    ca1 = (t32 >> 2) & 3
    ca2 = (t32 >> 4) & 3
    ca3 = (t32 >> 6) & 3

    nd0 = (d0 | (ca0 == 2)) & (ca0 != 3)
    nd1 = (d1 | (ca1 == 2)) & (ca1 != 3)
    nd2 = (d2 | (ca2 == 2)) & (ca2 != 3)
    nd3 = (d3 | (ca3 == 2)) & (ca3 != 3)
    nr0 = tl.where(ca0 != 0, now + tl.where(ca0 == 1, 24.0, 85.0), r0)
    nr1 = tl.where(ca1 != 0, now + tl.where(ca1 == 1, 24.0, 85.0), r1)
    nr2 = tl.where(ca2 != 0, now + tl.where(ca2 == 1, 24.0, 85.0), r2)
    nr3 = tl.where(ca3 != 0, now + tl.where(ca3 == 1, 24.0, 85.0), r3)
    new_last = tl.where(t32 != 0, now, old_last)

    cp0 = (ca0 == 1) | (ca0 == 2)
    cp1 = (ca1 == 1) | (ca1 == 2)
    cp2 = (ca2 == 1) | (ca2 == 2)
    cp3 = (ca3 == 1) | (ca3 == 2)
    tl.store(Prior + b * 4 + 0, tl.where(cp0, s0, p0))
    tl.store(Prior + b * 4 + 1, tl.where(cp1, s1, p1))
    tl.store(Prior + b * 4 + 2, tl.where(cp2, s2, p2))
    tl.store(Prior + b * 4 + 3, tl.where(cp3, s3, p3))
    tl.store(Strike + b * 4 + 0, tl.where(cp0, now, s0))
    tl.store(Strike + b * 4 + 1, tl.where(cp1, now, s1))
    tl.store(Strike + b * 4 + 2, tl.where(cp2, now, s2))
    tl.store(Strike + b * 4 + 3, tl.where(cp3, now, s3))
    tl.store(Chain + b, tl.where((token > 0) & (now - old_last < 130.0), old_chain + 1.0, 0.0))

    ix = tl.maximum(tick, 0)
    grid_ptr = Grid + b * stride_grid_b + ix
    tl.store(grid_ptr, token | tl.load(grid_ptr))
    tl.store(LastEvent + b, tl.where(token > 0, tick, old_last_ev))
    tl.store(Prev + b * 3 + 0, tick)
    tl.store(Prev + b * 3 + 1, delta)
    tl.store(Prev + b * 3 + 2, token)
    tl.store(Down + b * 4 + 0, nd0.to(tl.int8))
    tl.store(Down + b * 4 + 1, nd1.to(tl.int8))
    tl.store(Down + b * 4 + 2, nd2.to(tl.int8))
    tl.store(Down + b * 4 + 3, nd3.to(tl.int8))
    tl.store(Ready + b * 4 + 0, nr0)
    tl.store(Ready + b * 4 + 1, nr1)
    tl.store(Ready + b * 4 + 2, nr2)
    tl.store(Ready + b * 4 + 3, nr3)
    tl.store(Last + b, new_last)
    tl.store(Stopped + b, (old_stopped | (delta == 193)).to(tl.int8))


def sample_delta(raw, row, clock, prev, down, ready, last, end, deadline, last_event, chain, stopped,
                 noise, pos, delta_bias, capacity, deadlines, rapid_cost, rhythm_temp,
                 out_delta, out_tick, out_now, params, editing: bool) -> None:
    B = raw.shape[0]
    has_min_p = params.min_p > 0
    log_min_p = math.log(params.min_p) if has_min_p else 0.0
    _sample_delta_kernel[(B,)](
        raw, row, clock, prev, down, ready, last, end, deadline, last_event, chain, stopped,
        noise, pos, delta_bias, capacity, deadlines, rapid_cost, rhythm_temp,
        out_delta, out_tick, out_now,
        raw.stride(0), row.stride(0), clock.stride(0), deadline.stride(0), capacity.stride(0),
        noise.stride(0), noise.stride(1),
        clock.shape[1],
        float(params.temperature), float(params.density_bias), float(log_min_p),
        EDITING=editing, HAS_MIN_P=has_min_p, num_warps=4,
    )


def sample_token_advance(logits, delta, tick, now, clock, end, cap, capacity, deadlines,
                         down, ready, last, prior, strike, chain, stopped,
                         cue, noise, pos, repeat_cost, rapid_cost, art_weight,
                         seq, valid, grid, last_event, prev, params, editing: bool) -> None:
    B = logits.shape[0]
    has_min_p = params.min_p > 0
    log_min_p = math.log(params.min_p) if has_min_p else 0.0
    _sample_token_advance_kernel[(B,)](
        logits, delta, tick, now, clock, end, cap, capacity, deadlines,
        down, ready, last, prior, strike, chain, stopped,
        cue, noise, pos, repeat_cost, rapid_cost, art_weight,
        seq, valid, grid, last_event, prev,
        logits.stride(0), clock.stride(0), capacity.stride(0), cue.stride(0), cue.stride(1),
        noise.stride(0), noise.stride(1), seq.stride(0), seq.stride(1), valid.stride(0), grid.stride(0),
        clock.shape[1],
        float(params.temperature), float(params.hold_bias), float(params.chord_bias), float(log_min_p),
        EDITING=editing, HAS_MIN_P=has_min_p, num_warps=4,
    )
