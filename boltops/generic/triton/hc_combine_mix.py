# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT
"""Fused Triton kernels for single-GPU HyperConnection ``combine_and_mix`` & ``mix``.

Covers the full ``GatedResidual`` hot path used by Qwen4 (``hc_count=4``,
``H=2048`` / ``2560``, ``lowrank=256``) across decode (``T = 1..256``) and
prefill (``T > 256``), with zero IPC / AllReduce dependency and full CUDA/HIP
Graph compatibility:

1. ``_hc_combine_norm`` / ``_hc_combine_norm_row_split`` (reused from
   :mod:`boltops.generic.triton.hc_combine_norm` with optional preallocated
   output buffers) and ``_hc_grouped_rmsnorm`` (for ``hc_mix``).
2. ``_hc_down_silu_gemv_kernel`` (fused ``down_proj + split_silu`` for small
   ``T``) and ``_hc_split_silu_kernel`` (zero-copy split + SiLU after
   ``F.linear`` for larger ``T``).
3. ``_hc_up_gate_mix_gemv_kernel`` (small ``T``) and
   ``_hc_up_gate_mix_dot_kernel`` (MFMA ``tl.dot`` for ``T >= 8``): fuses
   ``up_proj`` + ``sigmoid`` + ``xn * gate`` + stream mean into a single
   kernel, completely eliminating the ``[T, HC * H]`` gate HBM round-trip and
   one kernel launch.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from boltops.generic.triton.hc_combine_norm import (
    _hc_combine_norm_kernel,
    _hc_combine_norm_row_split_kernel,
    _split,
    _split_supported,
)

# Crossover thresholds tuned on gfx936 (BW, 80 CUs) inside CUDA Graph.
_COMBINE_NORM_ROW_SPLIT_MIN_T = 320
_DOWN_SILU_FUSED_MAX_T = 1
_UP_GATE_MIX_GEMV_MAX_T = 1


# ---------------------------------------------------------------------------
# 1. Grouped Gemma RMSNorm (for `hc_mix`)
# ---------------------------------------------------------------------------


@triton.jit
def _hc_grouped_rmsnorm_kernel(
    res_ptr,
    w_ptr,
    y_ptr,
    stride_res,
    stride_y,
    HC_DIM: tl.constexpr,
    HC: tl.constexpr,
    W_SHARED: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
) -> None:
    NUM_TILES: tl.constexpr = triton.cdiv(HC_DIM, BLOCK_SIZE)
    NUM_TILES_PAD: tl.constexpr = triton.next_power_of_2(NUM_TILES)

    row = tl.program_id(0)
    stream = tl.program_id(1)
    tile_ids = tl.arange(0, NUM_TILES_PAD)
    offs_inner = tile_ids[:, None] * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)[None, :]
    mask_inner = offs_inner < HC_DIM
    offs = stream * HC_DIM + offs_inner
    w_offs = offs_inner if W_SHARED else offs

    x = tl.load(res_ptr + row * stride_res + offs, mask_inner, other=0.0).to(tl.float32)
    sum_sq = tl.sum(tl.sum(x * x, axis=1), axis=0)
    rrms = tl.rsqrt(sum_sq / HC_DIM + EPS)

    w = tl.load(w_ptr + w_offs, mask_inner, other=0.0).to(tl.float32)
    y = x * rrms
    y += y * w
    tl.store(y_ptr + row * stride_y + offs, y, mask=mask_inner)


@triton.jit
def _hc_grouped_rmsnorm_row_split_kernel(
    res_ptr,
    w_ptr,
    y_ptr,
    DIM: tl.constexpr,
    HC_DIM: tl.constexpr,
    HC: tl.constexpr,
    BLOCK_A: tl.constexpr,
    BLOCK_B: tl.constexpr,
    W_SHARED: tl.constexpr,
    EPS: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    s = tl.arange(0, HC)
    ia = tl.arange(0, BLOCK_A)
    ib = tl.arange(0, BLOCK_B)
    s_off = s[:, None] * HC_DIM
    base = row * DIM + s_off

    offs_a = base + ia[None, :]
    offs_b = base + (BLOCK_A + ib)[None, :]
    offs_w_a = ia[None, :] if W_SHARED else s_off + ia[None, :]
    offs_w_b = (BLOCK_A + ib)[None, :] if W_SHARED else s_off + (BLOCK_A + ib)[None, :]

    xa = tl.load(res_ptr + offs_a).to(tl.float32)
    xb = tl.load(res_ptr + offs_b).to(tl.float32)
    sum_sq = tl.sum(xa * xa, axis=1) + tl.sum(xb * xb, axis=1)
    rrms = tl.rsqrt(sum_sq / HC_DIM + EPS)

    wa = tl.load(w_ptr + offs_w_a).to(tl.float32)
    wb = tl.load(w_ptr + offs_w_b).to(tl.float32)
    ya = xa * rrms[:, None]
    ya += ya * wa
    yb = xb * rrms[:, None]
    yb += yb * wb
    tl.store(y_ptr + offs_a, ya)
    tl.store(y_ptr + offs_b, yb)


# ---------------------------------------------------------------------------
# 2. Zero-copy split + SiLU (post `F.linear`) & fused small-T `down_proj + silu`
# ---------------------------------------------------------------------------


@triton.jit
def _hc_split_silu_kernel(
    down_ptr,
    lora_ptr,
    inj_ptr,
    stride_down,
    stride_lora,
    stride_inj,
    N_TOKENS,
    LOWRANK: tl.constexpr,
    LOWRANK_PAD: tl.constexpr,
    HC: tl.constexpr,
    HC_PAD: tl.constexpr,
    ROWS_PER_CTA: tl.constexpr,
    WRITE_INJ: tl.constexpr,
) -> None:
    pid = tl.program_id(0)
    rows = pid * ROWS_PER_CTA + tl.arange(0, ROWS_PER_CTA)
    row_mask = rows < N_TOKENS

    cols = tl.arange(0, LOWRANK_PAD)
    col_mask = cols < LOWRANK
    mask = row_mask[:, None] & col_mask[None, :]

    x = tl.load(
        down_ptr + rows[:, None] * stride_down + cols[None, :],
        mask=mask,
        other=0.0,
    ).to(tl.float32)
    xs = x * (1.0 / HC)
    y = xs * tl.sigmoid(xs)
    tl.store(
        lora_ptr + rows[:, None] * stride_lora + cols[None, :],
        y.to(lora_ptr.dtype.element_ty),
        mask=mask,
    )

    if WRITE_INJ:
        icols = tl.arange(0, HC_PAD)
        imask = row_mask[:, None] & (icols[None, :] < HC)
        inj = tl.load(
            down_ptr + rows[:, None] * stride_down + (LOWRANK + icols)[None, :],
            mask=imask,
            other=0.0,
        )
        tl.store(
            inj_ptr + rows[:, None] * stride_inj + icols[None, :],
            inj,
            mask=imask,
        )


@triton.jit
def _hc_down_silu_gemv_kernel(
    xn_ptr,
    w_down_ptr,
    lora_ptr,
    inj_ptr,
    stride_xn,
    stride_w,
    stride_lora,
    stride_inj,
    N_USEFUL,
    HYPER_H: tl.constexpr,
    LOWRANK: tl.constexpr,
    HC: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    WRITE_INJ: tl.constexpr,
) -> None:
    """Fused ``xn[t] @ w_down[:N_USEFUL]^T`` + ``split_silu`` for ultra-small T."""
    pid_n = tl.program_id(0)
    t = tl.program_id(1)

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N_USEFUL

    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    xn_row = xn_ptr + t * stride_xn
    w_base = w_down_ptr + offs_n[:, None] * stride_w

    for k0 in tl.static_range(0, HYPER_H, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        mask_k = offs_k < HYPER_H
        x = tl.load(xn_row + offs_k, mask=mask_k, other=0.0).to(tl.float32)
        w = tl.load(
            w_base + offs_k[None, :],
            mask=mask_n[:, None] & mask_k[None, :],
            other=0.0,
        ).to(tl.float32)
        acc += tl.sum(w * x[None, :], axis=1)

    lora_mask = offs_n < LOWRANK
    xs = acc * (1.0 / HC)
    lora_val = (xs * tl.sigmoid(xs)).to(lora_ptr.dtype.element_ty)
    tl.store(lora_ptr + t * stride_lora + offs_n, lora_val, mask=mask_n & lora_mask)

    if WRITE_INJ:
        inj_mask = mask_n & (offs_n >= LOWRANK) & (offs_n < LOWRANK + HC)
        tl.store(
            inj_ptr + t * stride_inj + (offs_n - LOWRANK),
            acc.to(inj_ptr.dtype.element_ty),
            mask=inj_mask,
        )


# ---------------------------------------------------------------------------
# 3. Fused `up_proj + sigmoid + gate_mix` (ZERO `[T, HC*H]` gate HBM traffic!)
# ---------------------------------------------------------------------------


@triton.jit
def _hc_up_gate_mix_gemv_kernel(
    lora_ptr,
    w_up_ptr,
    xn_ptr,
    out_ptr,
    stride_lora,
    stride_w,
    stride_xn,
    stride_out,
    H: tl.constexpr,
    LOWRANK: tl.constexpr,
    LOWRANK_PAD: tl.constexpr,
    HC: tl.constexpr,
    BLOCK_H: tl.constexpr,
) -> None:
    """Fused ``up_proj + gate_mix`` for ultra-small ``T`` (1 CTA per (H-tile, t))."""
    pid_h = tl.program_id(0)
    t = tl.program_id(1)

    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    mask_h = offs_h < H
    offs_r = tl.arange(0, LOWRANK_PAD)
    mask_r = offs_r < LOWRANK

    # Load lora_silu[t, :LOWRANK] once and reuse across all HC streams.
    lv = tl.load(lora_ptr + t * stride_lora + offs_r, mask=mask_r, other=0.0).to(
        tl.float32
    )

    mix = tl.zeros((BLOCK_H,), dtype=tl.float32)
    xn_row = xn_ptr + t * stride_xn
    for s in tl.static_range(0, HC):
        row_ids = s * H + offs_h
        w = tl.load(
            w_up_ptr + row_ids[:, None] * stride_w + offs_r[None, :],
            mask=mask_h[:, None] & mask_r[None, :],
            other=0.0,
        ).to(tl.float32)
        g = tl.sum(w * lv[None, :], axis=1)
        xv = tl.load(xn_row + row_ids, mask=mask_h, other=0.0).to(tl.float32)
        mix += tl.sigmoid(g) * xv

    out = (mix * (1.0 / HC)).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + t * stride_out + offs_h, out, mask=mask_h)


@triton.jit
def _hc_up_gate_mix_dot_kernel(
    lora_ptr,
    w_up_ptr,
    xn_ptr,
    out_ptr,
    stride_lora,
    stride_w,
    stride_xn,
    stride_out,
    N_TOKENS,
    H: tl.constexpr,
    LOWRANK: tl.constexpr,
    HC: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_K: tl.constexpr,
) -> None:
    """MFMA ``tl.dot`` fused ``up_proj + sigmoid + gate_mix``.

    Computes ``out[m, h] = (1/HC) * sum_s sigmoid(lora[m] @ w_up[s*H + h]^T) * xn[m, s*H + h]``
    directly in registers with zero ``[T, HC*H]`` gate HBM traffic.
    """
    pid_h = tl.program_id(0)
    pid_m = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    mask_m = offs_m < N_TOKENS
    mask_h = offs_h < H
    mask_mh = mask_m[:, None] & mask_h[None, :]

    mix = tl.zeros((BLOCK_M, BLOCK_H), dtype=tl.float32)

    if LOWRANK <= BLOCK_K:
        # Single-shot load of lora [BLOCK_M, LOWRANK] reused across all HC streams!
        offs_k = tl.arange(0, BLOCK_K)
        mask_k = offs_k < LOWRANK
        a = tl.load(
            lora_ptr + offs_m[:, None] * stride_lora + offs_k[None, :],
            mask=mask_m[:, None] & mask_k[None, :],
            other=0.0,
        )
        for s in tl.static_range(0, HC):
            w_rows = s * H + offs_h
            b = tl.load(
                w_up_ptr + w_rows[None, :] * stride_w + offs_k[:, None],
                mask=mask_k[:, None] & mask_h[None, :],
                other=0.0,
            )
            g = tl.dot(a, b, out_dtype=tl.float32)
            xv = tl.load(
                xn_ptr + offs_m[:, None] * stride_xn + w_rows[None, :],
                mask=mask_mh,
                other=0.0,
            ).to(tl.float32)
            mix += tl.sigmoid(g) * xv
    else:
        for s in tl.static_range(0, HC):
            w_rows = s * H + offs_h
            g = tl.zeros((BLOCK_M, BLOCK_H), dtype=tl.float32)
            for k0 in tl.static_range(0, LOWRANK, BLOCK_K):
                offs_k = k0 + tl.arange(0, BLOCK_K)
                mask_k = offs_k < LOWRANK
                a = tl.load(
                    lora_ptr + offs_m[:, None] * stride_lora + offs_k[None, :],
                    mask=mask_m[:, None] & mask_k[None, :],
                    other=0.0,
                )
                b = tl.load(
                    w_up_ptr + w_rows[None, :] * stride_w + offs_k[:, None],
                    mask=mask_k[:, None] & mask_h[None, :],
                    other=0.0,
                )
                g = tl.dot(a, b, acc=g, out_dtype=tl.float32)
            xv = tl.load(
                xn_ptr + offs_m[:, None] * stride_xn + w_rows[None, :],
                mask=mask_mh,
                other=0.0,
            ).to(tl.float32)
            mix += tl.sigmoid(g) * xv

    out = (mix * (1.0 / HC)).to(out_ptr.dtype.element_ty)
    tl.store(
        out_ptr + offs_m[:, None] * stride_out + offs_h[None, :],
        out,
        mask=mask_mh,
    )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _run_combine_norm_into(
    block_output: torch.Tensor,
    hidden_states: torch.Tensor,
    prev_injection: torch.Tensor,
    norm_weight: torch.Tensor,
    out_hidden_states: torch.Tensor,
    out_xn: torch.Tensor,
    eps: float,
    hc_count: int,
) -> None:
    T, dim = hidden_states.shape
    hc_dim = dim // hc_count
    w_shared = norm_weight.numel() == hc_dim
    if (
        T >= _COMBINE_NORM_ROW_SPLIT_MIN_T
        and hidden_states.is_contiguous()
        and out_hidden_states.is_contiguous()
        and out_xn.is_contiguous()
        and _split_supported(hc_dim)
    ):
        block_a, block_b = _split(hc_dim)
        _hc_combine_norm_row_split_kernel[(T,)](
            block_output,
            hidden_states,
            prev_injection,
            norm_weight,
            out_hidden_states,
            out_xn,
            block_output.stride(0),
            prev_injection.stride(0),
            dim,
            hc_dim,
            hc_count,
            BLOCK_A=block_a,
            BLOCK_B=block_b,
            W_SHARED=w_shared,
            EPS=eps,
            num_warps=4,
        )
    else:
        _hc_combine_norm_kernel[(T, hc_count)](
            block_output,
            hidden_states,
            prev_injection,
            norm_weight,
            out_hidden_states,
            out_xn,
            block_output.stride(0),
            hidden_states.stride(0),
            prev_injection.stride(0),
            out_hidden_states.stride(0),
            out_xn.stride(0),
            hc_dim,
            hc_count,
            W_SHARED=w_shared,
            EPS=eps,
            BLOCK_SIZE=512,
            launch_pdl=False,
        )


def _run_grouped_rmsnorm_into(
    hidden_states: torch.Tensor,
    norm_weight: torch.Tensor,
    out_xn: torch.Tensor,
    eps: float,
    hc_count: int,
) -> None:
    T, dim = hidden_states.shape
    hc_dim = dim // hc_count
    w_shared = norm_weight.numel() == hc_dim
    if (
        T >= _COMBINE_NORM_ROW_SPLIT_MIN_T
        and hidden_states.is_contiguous()
        and out_xn.is_contiguous()
        and _split_supported(hc_dim)
    ):
        block_a, block_b = _split(hc_dim)
        _hc_grouped_rmsnorm_row_split_kernel[(T,)](
            hidden_states,
            norm_weight,
            out_xn,
            dim,
            hc_dim,
            hc_count,
            BLOCK_A=block_a,
            BLOCK_B=block_b,
            W_SHARED=w_shared,
            EPS=eps,
            num_warps=4,
        )
    else:
        _hc_grouped_rmsnorm_kernel[(T, hc_count)](
            hidden_states,
            norm_weight,
            out_xn,
            hidden_states.stride(0),
            out_xn.stride(0),
            hc_dim,
            hc_count,
            W_SHARED=w_shared,
            EPS=eps,
            BLOCK_SIZE=512,
            num_warps=4,
        )


def _run_mix_tail(
    xn: torch.Tensor,
    w_down_inject: torch.Tensor,
    w_up: torch.Tensor,
    out_block_input: torch.Tensor,
    out_new_injection: torch.Tensor | None,
    hc_count: int,
    use_combine: bool,
) -> None:
    T, hyper_h = xn.shape
    h = hyper_h // hc_count
    lowrank = w_up.size(1)
    lowrank_pad = triton.next_power_of_2(lowrank)
    hc_pad = triton.next_power_of_2(hc_count)

    lora_silu = xn.new_empty((T, lowrank))
    inj_arg = out_new_injection if (use_combine and out_new_injection is not None) else lora_silu
    inj_stride = inj_arg.stride(0)

    # Step 2: down_proj + split_silu
    if T <= _DOWN_SILU_FUSED_MAX_T:
        n_useful = (lowrank + hc_count) if use_combine else lowrank
        block_n = 4
        block_k = 512
        grid = (triton.cdiv(n_useful, block_n), T)
        _hc_down_silu_gemv_kernel[grid](
            xn,
            w_down_inject,
            lora_silu,
            inj_arg,
            xn.stride(0),
            w_down_inject.stride(0),
            lora_silu.stride(0),
            inj_stride,
            n_useful,
            HYPER_H=hyper_h,
            LOWRANK=lowrank,
            HC=hc_count,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            WRITE_INJ=use_combine,
            num_warps=4,
        )
    else:
        down_all = F.linear(xn, w_down_inject)
        rows_per_cta = 4 if T >= 16 else 1
        grid = (triton.cdiv(T, rows_per_cta),)
        _hc_split_silu_kernel[grid](
            down_all,
            lora_silu,
            inj_arg,
            down_all.stride(0),
            lora_silu.stride(0),
            inj_stride,
            T,
            LOWRANK=lowrank,
            LOWRANK_PAD=lowrank_pad,
            HC=hc_count,
            HC_PAD=hc_pad,
            ROWS_PER_CTA=rows_per_cta,
            WRITE_INJ=use_combine,
            num_warps=4,
        )

    # Step 3: fused up_proj + sigmoid + gate_mix
    if T <= _UP_GATE_MIX_GEMV_MAX_T:
        block_h = 16
        grid = (triton.cdiv(h, block_h), T)
        _hc_up_gate_mix_gemv_kernel[grid](
            lora_silu,
            w_up,
            xn,
            out_block_input,
            lora_silu.stride(0),
            w_up.stride(0),
            xn.stride(0),
            out_block_input.stride(0),
            H=h,
            LOWRANK=lowrank,
            LOWRANK_PAD=lowrank_pad,
            HC=hc_count,
            BLOCK_H=block_h,
            num_warps=4,
        )
    else:
        block_k = min(256, lowrank_pad)
        if T <= 16:
            block_m, block_h, num_warps = 16, 32, 4
        elif T <= 64:
            block_m, block_h, num_warps = 32, 32, 4
        else:
            block_m, block_h, num_warps = 64, 64, 8
        grid = (triton.cdiv(h, block_h), triton.cdiv(T, block_m))
        _hc_up_gate_mix_dot_kernel[grid](
            lora_silu,
            w_up,
            xn,
            out_block_input,
            lora_silu.stride(0),
            w_up.stride(0),
            xn.stride(0),
            out_block_input.stride(0),
            T,
            H=h,
            LOWRANK=lowrank,
            HC=hc_count,
            BLOCK_M=block_m,
            BLOCK_H=block_h,
            BLOCK_K=block_k,
            num_warps=num_warps,
        )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def hc_combine_and_mix(
    block_output: torch.Tensor,
    hidden_states: torch.Tensor,
    prev_injection: torch.Tensor,
    norm_weight: torch.Tensor,
    w_down_inject: torch.Tensor,
    w_up: torch.Tensor,
    eps: float = 1e-6,
    hc_count: int = 4,
    use_combine: bool = True,
    out_hidden_states: torch.Tensor | None = None,
    out_block_input: torch.Tensor | None = None,
    out_new_injection: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Fused HyperConnection ``combine_and_mix`` (combine + norm + down/silu + up/gate_mix)."""
    T, hyper_h = hidden_states.shape
    assert hyper_h % hc_count == 0
    h = hyper_h // hc_count
    assert block_output.shape == (T, h)
    assert prev_injection.shape == (T, hc_count)
    assert norm_weight.is_contiguous() and norm_weight.numel() in (h, hyper_h)
    assert w_up.size(0) == hyper_h and w_down_inject.size(1) == hyper_h

    if out_hidden_states is None:
        out_hidden_states = torch.empty_like(hidden_states)
    if out_block_input is None:
        out_block_input = hidden_states.new_empty((T, h))
    if use_combine and out_new_injection is None:
        out_new_injection = hidden_states.new_empty((T, hc_count))
    if T == 0:
        return out_hidden_states, out_block_input, (out_new_injection if use_combine else None)

    xn = hidden_states.new_empty(hidden_states.shape)
    _run_combine_norm_into(
        block_output,
        hidden_states,
        prev_injection,
        norm_weight,
        out_hidden_states,
        xn,
        eps,
        hc_count,
    )
    _run_mix_tail(
        xn,
        w_down_inject,
        w_up,
        out_block_input,
        out_new_injection if use_combine else None,
        hc_count,
        use_combine,
    )
    return out_hidden_states, out_block_input, (out_new_injection if use_combine else None)


def hc_mix(
    hidden_states: torch.Tensor,
    norm_weight: torch.Tensor,
    w_down_inject: torch.Tensor,
    w_up: torch.Tensor,
    eps: float = 1e-6,
    hc_count: int = 4,
    use_combine: bool = True,
    out_block_input: torch.Tensor | None = None,
    out_new_injection: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Fused HyperConnection ``mix`` (grouped norm + down/silu + up/gate_mix)."""
    T, hyper_h = hidden_states.shape
    assert hyper_h % hc_count == 0
    h = hyper_h // hc_count
    assert norm_weight.is_contiguous() and norm_weight.numel() in (h, hyper_h)
    assert w_up.size(0) == hyper_h and w_down_inject.size(1) == hyper_h

    if out_block_input is None:
        out_block_input = hidden_states.new_empty((T, h))
    if use_combine and out_new_injection is None:
        out_new_injection = hidden_states.new_empty((T, hc_count))
    if T == 0:
        return hidden_states, out_block_input, (out_new_injection if use_combine else None)

    xn = hidden_states.new_empty(hidden_states.shape)
    _run_grouped_rmsnorm_into(hidden_states, norm_weight, xn, eps, hc_count)
    _run_mix_tail(
        xn,
        w_down_inject,
        w_up,
        out_block_input,
        out_new_injection if use_combine else None,
        hc_count,
        use_combine,
    )
    return hidden_states, out_block_input, (out_new_injection if use_combine else None)


__all__ = ["hc_combine_and_mix", "hc_mix"]
