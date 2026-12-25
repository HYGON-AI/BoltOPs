# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
# Modified by Hygon Information Technology Co., Ltd., 2026.
# Upstream: https://github.com/NVIDIA/Megatron-LM/blob/def813820c15b7f15211fdfb0e8caa14d51677de/megatron/core/fusions/fused_mla_yarn_rope_apply.py
#
# Copyright (c) 2019-2025, NVIDIA CORPORATION. All rights reserved.
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions
# are met:
#  * Redistributions of source code must retain the above copyright
#    notice, this list of conditions and the following disclaimer.
#  * Redistributions in binary form must reproduce the above copyright
#    notice, this list of conditions and the following disclaimer in the
#    documentation and/or other materials provided with the distribution.
#  * Neither the name of NVIDIA CORPORATION nor the names of its
#    contributors may be used to endorse or promote products derived
#    from this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS ``AS IS'' AND ANY
# EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
# PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR
# CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
# EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
# PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
# PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY
# OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
# (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

"""Megatron-compatible inplace MLA RoPE and its input gradient."""

from typing import Optional

import torch
import triton
import triton.language as tl


@triton.jit
def _get_thd_token_idx(cu_seqlens, pid_m, seq_num, cp_rank, cp_size):
    # Cast ``pid_m`` and ``cu_seqlens`` loads to a single shared dtype so
    # the loop-body reassignments don't surface as
    # "initial value is int32 but redefined as int64" in newer Triton
    # versions (which promote ``// Python_int`` to int64).
    pid_m = pid_m.to(tl.int64)
    token_idx = tl.full((), -1, dtype=tl.int64)
    this_seq_len = tl.full((), 0, dtype=tl.int64)
    seq_idx = 0
    last_cum_seqlen = tl.load(cu_seqlens).to(tl.int64) // cp_size
    while seq_idx < seq_num:
        cur_cum_seqlen = tl.load(cu_seqlens + seq_idx + 1).to(tl.int64) // cp_size
        if token_idx == -1 and cur_cum_seqlen > pid_m:
            token_idx = pid_m - last_cum_seqlen
            this_seq_len = cur_cum_seqlen - last_cum_seqlen
        last_cum_seqlen = cur_cum_seqlen
        seq_idx += 1
    # Padding tokens beyond cu_seqlens[-1] (from THD CUDA-graph padding)
    # never match any sequence, leaving token_idx == -1.  Clamp to 0 so
    # the cos/sin table loads stay in-bounds; the wrong RoPE result is
    # harmless because padding positions are excluded by loss_mask.
    if token_idx == -1:
        token_idx = tl.full((), 0, dtype=tl.int64)
    if cp_size > 1:
        if token_idx < this_seq_len // 2:
            token_idx = token_idx + cp_rank * this_seq_len // 2
        else:
            token_idx = (token_idx - this_seq_len // 2) + (
                2 * cp_size - cp_rank - 1
            ) * this_seq_len // 2
    return token_idx


@triton.jit
def _mla_rope_fwd_inplace_kernel(
    Q,
    COS,
    SIN,
    nope_dim,
    emb_dim: tl.constexpr,
    head_num: tl.constexpr,
    batch_size,
    seq_num,
    cu_seqlens_q,
    position_ids,
    stride_x_seq,
    stride_x_nheads,
    stride_cos_seq,
    stride_sin_seq,
    cp_rank,
    cp_size,
    INVERSE: tl.constexpr,
    REMOVE_INTERLEAVING: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """
    Forward pass: apply RoPE inplace to the trailing emb_dim elements.
    Reads from interleaved layout, writes back to interleaved layout.

    Input:
        Q: [seq_len, batch_size, head_num, nope_dim + emb_dim]
            or [total_seq_len, head_num, nope_dim + emb_dim]
        COS/SIN: [max_seq_len, emb_dim]

        batch_size: batch size for sbhd format, not used for thd format
        seq_num: number of sequences for thd format, not used for sbhd format
        cu_seqlens_q: [seq_num + 1] accumulated sequence lengths for thd format
    """
    pid_m = tl.program_id(axis=0)
    pid_head = tl.program_id(axis=1)

    if position_ids is not None:
        token_idx = tl.load(position_ids + pid_m)
    elif cu_seqlens_q is None:
        token_idx = pid_m // batch_size
    else:
        token_idx = _get_thd_token_idx(cu_seqlens_q, pid_m, seq_num, cp_rank, cp_size)

    cos_left = tl.load(COS + token_idx * stride_cos_seq + tl.arange(0, emb_dim // 2))
    sin_left = tl.load(SIN + token_idx * stride_sin_seq + tl.arange(0, emb_dim // 2))
    cos_right = tl.load(
        COS + token_idx * stride_cos_seq + emb_dim // 2 + tl.arange(0, emb_dim // 2)
    )
    sin_right = tl.load(
        SIN + token_idx * stride_sin_seq + emb_dim // 2 + tl.arange(0, emb_dim // 2)
    )
    if INVERSE:
        sin_left = -sin_left
        sin_right = -sin_right
    cos_left = cos_left.expand_dims(0).broadcast_to(BLOCK_H, emb_dim // 2)
    sin_left = sin_left.expand_dims(0).broadcast_to(BLOCK_H, emb_dim // 2)
    cos_right = cos_right.expand_dims(0).broadcast_to(BLOCK_H, emb_dim // 2)
    sin_right = sin_right.expand_dims(0).broadcast_to(BLOCK_H, emb_dim // 2)

    Q = Q + pid_m * stride_x_seq + pid_head * BLOCK_H * stride_x_nheads

    x_off = tl.arange(0, BLOCK_H)[:, None] * stride_x_nheads + nope_dim
    mask = (pid_head * BLOCK_H + tl.arange(0, BLOCK_H))[:, None] < head_num
    # x1 = t[..., 0::2], x2 = t[..., 1::2], split from one contiguous load of the emb_dim elements.
    x_emb_off = x_off + tl.arange(0, emb_dim)[None, :]
    x = tl.load(Q + x_emb_off, mask=mask)
    x_1, x_2 = tl.split(tl.reshape(x, (BLOCK_H, emb_dim // 2, 2)))

    # x_left = x_1 * cos_left - x_2 * sin_left, x_right = x_2 * cos_right + x_1 * sin_right.
    # The products are paired into FMAs explicitly: the pairing the compiler picks on its own
    # changes with the load pattern and with BLOCK_H. These are the pairings the kernel compiled
    # to with two stride-2 loads, so the rounding is unchanged.
    x_left = tl.fma(x_1, cos_left, -(x_2 * sin_left))
    if INVERSE:
        x_right = tl.fma(x_2, cos_right, x_1 * sin_right)
    else:
        x_right = tl.fma(x_1, sin_right, x_2 * cos_right)

    if REMOVE_INTERLEAVING:
        tl.store(Q + x_emb_off, tl.interleave(x_left, x_right), mask=mask)
    else:
        # The interleaved input and split output layouts alias. Finish all loads
        # before any warp stores to the overlapping destination addresses.
        tl.debug_barrier()
        x_left_off = x_off + tl.arange(0, emb_dim // 2)[None, :]
        x_right_off = x_left_off + emb_dim // 2
        tl.store(Q + x_left_off, x_left, mask=mask)
        tl.store(Q + x_right_off, x_right, mask=mask)


_autotuned_mla_rope_fwd_inplace_kernel = triton.autotune(
    configs=[
        triton.Config({"BLOCK_H": 1}),
        triton.Config({"BLOCK_H": 2}),
        triton.Config({"BLOCK_H": 4}),
        triton.Config({"BLOCK_H": 8}),
        triton.Config({"BLOCK_H": 16}),
        triton.Config({"BLOCK_H": 32}),
        triton.Config({"BLOCK_H": 64}),
        triton.Config({"BLOCK_H": 128}),
    ],
    key=["emb_dim", "head_num"],
    restore_value=["Q"],
)(_mla_rope_fwd_inplace_kernel)


@triton.jit
def _mla_rope_bwd_inplace_kernel(
    DO,
    COS,
    SIN,
    nope_dim,
    emb_dim: tl.constexpr,
    head_num: tl.constexpr,
    batch_size,
    seq_num,
    cu_seqlens_q,
    position_ids,
    stride_x_seq,
    stride_x_nheads,
    stride_cos_seq,
    stride_sin_seq,
    cp_rank,
    cp_size,
    INVERSE: tl.constexpr,
    REMOVE_INTERLEAVING: tl.constexpr,
    BLOCK_H: tl.constexpr,
    CONTIGUOUS_IO: tl.constexpr = False,
):
    """
    Backward pass: inverse RoPE inplace on the trailing emb_dim elements.
    Reads from interleaved layout, writes to interleaved layout.

    Input:
        DO: [seq_len, batch_size, head_num, nope_dim + emb_dim]
            or [total_seq_len, head_num, nope_dim + emb_dim]
        COS/SIN: [max_seq_len, emb_dim]

        batch_size, seq_num, and cu_seqlens_q are the same as in the forward pass
    """
    pid_m = tl.program_id(axis=0)
    pid_head = tl.program_id(axis=1)

    if position_ids is not None:
        token_idx = tl.load(position_ids + pid_m)
    elif cu_seqlens_q is None:
        token_idx = pid_m // batch_size
    else:
        token_idx = _get_thd_token_idx(cu_seqlens_q, pid_m, seq_num, cp_rank, cp_size)

    cos_left = tl.load(COS + token_idx * stride_cos_seq + tl.arange(0, emb_dim // 2))
    sin_left = tl.load(SIN + token_idx * stride_sin_seq + tl.arange(0, emb_dim // 2))
    cos_right = tl.load(
        COS + token_idx * stride_cos_seq + emb_dim // 2 + tl.arange(0, emb_dim // 2)
    )
    sin_right = tl.load(
        SIN + token_idx * stride_sin_seq + emb_dim // 2 + tl.arange(0, emb_dim // 2)
    )
    if INVERSE:
        sin_left = -sin_left
        sin_right = -sin_right
    cos_left = cos_left.expand_dims(0).broadcast_to(BLOCK_H, emb_dim // 2)
    sin_left = sin_left.expand_dims(0).broadcast_to(BLOCK_H, emb_dim // 2)
    cos_right = cos_right.expand_dims(0).broadcast_to(BLOCK_H, emb_dim // 2)
    sin_right = sin_right.expand_dims(0).broadcast_to(BLOCK_H, emb_dim // 2)

    DO = DO + pid_m * stride_x_seq + pid_head * BLOCK_H * stride_x_nheads

    x_off = tl.arange(0, BLOCK_H)[:, None] * stride_x_nheads + nope_dim
    mask = (pid_head * BLOCK_H + tl.arange(0, BLOCK_H))[:, None] < head_num
    if CONTIGUOUS_IO:
        tl.static_assert(REMOVE_INTERLEAVING)
        x_emb_off = x_off + tl.arange(0, emb_dim)[None, :]
        x = tl.load(DO + x_emb_off, mask=mask)
        x_left, x_right = tl.split(tl.reshape(x, (BLOCK_H, emb_dim // 2, 2)))
    elif REMOVE_INTERLEAVING:
        x_1_off = x_off + tl.arange(0, emb_dim // 2)[None, :] * 2
        x_2_off = x_1_off + 1
        x_left = tl.load(DO + x_1_off, mask=mask)
        x_right = tl.load(DO + x_2_off, mask=mask)
    else:
        x_left_off = x_off + tl.arange(0, emb_dim // 2)[None, :]
        x_right_off = x_left_off + emb_dim // 2
        x_left = tl.load(DO + x_left_off, mask=mask)
        x_right = tl.load(DO + x_right_off, mask=mask)
        x_1_off = x_off + tl.arange(0, emb_dim // 2)[None, :] * 2
        x_2_off = x_1_off + 1

    x_1 = x_left * cos_left + x_right * sin_right
    x_2 = -x_left * sin_left + x_right * cos_right

    if CONTIGUOUS_IO:
        tl.store(DO + x_emb_off, tl.interleave(x_1, x_2), mask=mask)
    else:
        if not REMOVE_INTERLEAVING:
            # The split input and interleaved output layouts alias. Finish all loads
            # before any warp stores to the overlapping destination addresses.
            tl.debug_barrier()
        tl.store(DO + x_1_off, x_1, mask=mask)
        tl.store(DO + x_2_off, x_2, mask=mask)


_autotuned_mla_rope_bwd_inplace_kernel = triton.autotune(
    configs=[
        triton.Config({"BLOCK_H": 1}),
        triton.Config({"BLOCK_H": 2}),
        triton.Config({"BLOCK_H": 4}),
        triton.Config({"BLOCK_H": 8}),
        triton.Config({"BLOCK_H": 16}),
        triton.Config({"BLOCK_H": 32}),
        triton.Config({"BLOCK_H": 64}),
        triton.Config({"BLOCK_H": 128}),
    ],
    key=["emb_dim", "head_num"],
    restore_value=["DO"],
)(_mla_rope_bwd_inplace_kernel)


@triton.jit
def _mla_rope_single_head_inplace_kernel(
    X,
    COS,
    SIN,
    CU_SEQLENS,
    POSITION_IDS,
    num_tokens,
    nope_dim,
    stride_x_seq,
    stride_cos_seq,
    stride_sin_seq,
    SEQ_NUM: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    EMB_DIM: tl.constexpr,
    INVERSE: tl.constexpr,
    BACKWARD: tl.constexpr,
    CONTIGUOUS_IO: tl.constexpr = False,
    FWD_FP32_MUL: tl.constexpr = False,
):
    """Tile tokens instead of heads for interleaved single-head THD inputs."""
    rows = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    valid = rows[:, None] < num_tokens
    if POSITION_IDS is not None:
        token_idx = tl.load(POSITION_IDS + rows, rows < num_tokens, other=0)
    else:
        # Reduce in groups of 16 to keep sequence lookup within a lane group.
        seq_tile: tl.constexpr = min(triton.next_power_of_2(SEQ_NUM), 16)
        seqs = tl.arange(0, seq_tile)
        start = tl.full((BLOCK_ROWS,), 0, tl.int32)
        for group in tl.static_range(triton.cdiv(SEQ_NUM, 16)):
            idx = seqs + group * 16
            starts = tl.load(CU_SEQLENS + idx, idx < SEQ_NUM, other=0)
            latest = tl.max(tl.where(starts[None, :] <= rows[:, None], starts[None, :], 0), axis=1)
            start = tl.maximum(start, latest)
        end = tl.load(CU_SEQLENS + SEQ_NUM)
        # As in the general THD kernel, CUDA-graph padding uses position 0.
        token_idx = tl.where(rows < end, rows - start, 0)

    cols = tl.arange(0, EMB_DIM // 2)
    cos_off = token_idx[:, None] * stride_cos_seq + cols[None, :]
    sin_off = token_idx[:, None] * stride_sin_seq + cols[None, :]
    cos_left = tl.load(COS + cos_off, valid, other=0)
    sin_left = tl.load(SIN + sin_off, valid, other=0)
    cos_right = tl.load(COS + cos_off + EMB_DIM // 2, valid, other=0)
    sin_right = tl.load(SIN + sin_off + EMB_DIM // 2, valid, other=0)
    if INVERSE:
        sin_left = -sin_left
        sin_right = -sin_right

    off = rows[:, None] * stride_x_seq + nope_dim
    if BACKWARD:
        if CONTIGUOUS_IO:
            x_emb_off = off + tl.arange(0, EMB_DIM)[None, :]
            pair = tl.load(X + x_emb_off, valid, other=0)
            x_left, x_right = tl.split(tl.reshape(pair, (BLOCK_ROWS, EMB_DIM // 2, 2)))
        else:
            x_1_off = off + cols[None, :] * 2
            x_2_off = x_1_off + 1
            x_left = tl.load(X + x_1_off, valid, other=0)
            x_right = tl.load(X + x_2_off, valid, other=0)
        # Match the single-head reference: round each product to BF16 before
        # addition, even if the row tile enables AMD's packed contraction.
        lcos = (x_left.to(tl.float32) * cos_left.to(tl.float32)).to(tl.bfloat16)
        rsin = (x_right.to(tl.float32) * sin_right.to(tl.float32)).to(tl.bfloat16)
        lsin = ((-x_left).to(tl.float32) * sin_left.to(tl.float32)).to(tl.bfloat16)
        rcos = (x_right.to(tl.float32) * cos_right.to(tl.float32)).to(tl.bfloat16)
        x_1 = lcos.to(tl.float32) + rsin.to(tl.float32)
        x_2 = lsin.to(tl.float32) + rcos.to(tl.float32)
        if CONTIGUOUS_IO:
            tl.store(X + x_emb_off, tl.interleave(x_1, x_2), valid)
        else:
            tl.store(X + x_1_off, x_1, valid)
            tl.store(X + x_2_off, x_2, valid)
    else:
        x_emb_off = off + tl.arange(0, EMB_DIM)[None, :]
        x = tl.load(X + x_emb_off, valid, other=0)
        x_1, x_2 = tl.split(tl.reshape(x, (BLOCK_ROWS, EMB_DIM // 2, 2)))
        # Preserve the reference's FP32 multiply and BF16 rounding on the larger tile.
        mul_dtype: tl.constexpr = tl.float32 if FWD_FP32_MUL else tl.bfloat16
        left_product = (x_2.to(mul_dtype) * sin_left.to(mul_dtype)).to(tl.bfloat16)
        x_left = tl.fma(x_1, cos_left, -left_product)
        if INVERSE:
            right_product = (x_1.to(mul_dtype) * sin_right.to(mul_dtype)).to(tl.bfloat16)
            x_right = tl.fma(x_2, cos_right, right_product)
        else:
            right_product = (x_2.to(mul_dtype) * cos_right.to(mul_dtype)).to(tl.bfloat16)
            x_right = tl.fma(x_1, sin_right, right_product)
        tl.store(X + x_emb_off, tl.interleave(x_left, x_right), valid)


def _launch_mla_rope_inplace(
    x,
    cos,
    sin,
    nope_dim,
    emb_dim,
    batch_size,
    seq_num,
    cu_seqlens_q,
    position_ids,
    cp_rank,
    cp_size,
    *,
    inverse,
    remove_interleaving,
    backward=False,
):
    num_tokens, nheads, head_dim = x.shape
    # Keep the original path for other precisions and layouts.
    bf16_thd = (
        remove_interleaving
        and emb_dim == 64
        and nope_dim % 8 == 0
        and cu_seqlens_q is not None
        and cp_size == 1
        and x.dtype == cos.dtype == sin.dtype == torch.bfloat16
        and x.is_contiguous()
        and cos.stride(-1) == sin.stride(-1) == 1
        and x.is_cuda
    )
    if (
        bf16_thd
        and nheads == 1
        and num_tokens >= 512
        and (position_ids is not None or (cu_seqlens_q.dtype == torch.int32 and 0 < seq_num <= 32))
    ):
        # Measurements on BW1100 showed different tile crossovers for the two modes.
        tuned = False
        fwd_fp32_mul = False
        if cos.stride(0) == sin.stride(0) == emb_dim:
            if position_ids is not None:
                tuned = (
                    1024 <= num_tokens <= 4096
                    and head_dim in (128, 256, 512)
                    and position_ids.dtype == torch.int32
                    and position_ids.stride(0) == 1
                )
            elif (
                2560 <= num_tokens <= 8192
                and head_dim in (128, 256, 512)
                and 16 <= seq_num <= 32
                and cu_seqlens_q.stride(0) == 1
            ):
                aligned = x.data_ptr() % 16 == cos.data_ptr() % 16 == sin.data_ptr() % 16 == 0
                # Expand the 32-row tile only for aligned views; preserve existing
                # dispatch for the previously tuned unaligned workload.
                tuned = aligned or (
                    num_tokens <= 4352 and head_dim == 512 and seq_num == 18
                )
                fwd_fp32_mul = aligned and not backward
        block_rows, num_warps = (8, 4)
        if tuned:
            block_rows, num_warps = (
                (32, 4) if position_ids is None and (backward or fwd_fp32_mul) else (16, 8)
            )
        _mla_rope_single_head_inplace_kernel[(triton.cdiv(num_tokens, block_rows),)](
            x,
            cos,
            sin,
            cu_seqlens_q,
            position_ids,
            num_tokens,
            nope_dim,
            x.stride(0),
            cos.stride(0),
            sin.stride(0),
            SEQ_NUM=seq_num if position_ids is None else 0,
            BLOCK_ROWS=block_rows,
            EMB_DIM=emb_dim,
            INVERSE=inverse,
            BACKWARD=backward,
            CONTIGUOUS_IO=tuned and backward,
            FWD_FP32_MUL=fwd_fp32_mul,
            num_warps=num_warps,
        )
        return

    args = (
        x,
        cos,
        sin,
        nope_dim,
        emb_dim,
        nheads,
        batch_size,
        seq_num,
        cu_seqlens_q,
        position_ids,
        x.stride(0),
        x.stride(1),
        cos.stride(0),
        sin.stride(0),
        cp_rank,
        cp_size,
    )
    wide_128 = head_dim == 128 and num_tokens >= 512
    if (
        bf16_thd
        and nheads == 64
        and (backward or wide_128)
        # Offset views and unaligned coefficient strides can change BF16 lowering.
        and x.data_ptr() % 16 == cos.data_ptr() % 16 == sin.data_ptr() % 16 == 0
        and x.stride(0) % 8 == x.stride(1) % 8 == 0
        and cos.stride(0) % 16 == sin.stride(0) % 16 == 0
    ):
        if backward:
            _mla_rope_bwd_inplace_kernel[(num_tokens, 1)](
                *args,
                INVERSE=inverse,
                REMOVE_INTERLEAVING=True,
                BLOCK_H=64,
                CONTIGUOUS_IO=True,
                num_warps=2 if wide_128 else 4,
            )
        else:
            _mla_rope_fwd_inplace_kernel[(num_tokens, 1)](
                *args,
                INVERSE=inverse,
                REMOVE_INTERLEAVING=True,
                BLOCK_H=64,
                # The position_ids path needs the 4-warp lowering to keep
                # BF16 arithmetic consistent with the generic kernel.
                num_warps=4 if position_ids is not None else 2,
            )
        return

    kernel = (
        _autotuned_mla_rope_bwd_inplace_kernel
        if backward
        else _autotuned_mla_rope_fwd_inplace_kernel
    )
    grid = lambda meta: (num_tokens, triton.cdiv(nheads, meta['BLOCK_H']))
    kernel[grid](*args, INVERSE=inverse, REMOVE_INTERLEAVING=remove_interleaving)


def mla_rope_fwd_inplace(
    q: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    nope_dim: int,
    emb_dim: int,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    cp_rank: int = 0,
    cp_size: int = 1,
    rotary_interleaved: bool = False,
    inverse: bool = False,
    remove_interleaving: bool = False,
    position_ids: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Apply MLA RoPE in place, without creating an autograd node."""
    assert not rotary_interleaved
    max_seqlen = None
    batch_size = None
    seq_num = None
    if cu_seqlens_q is None:
        # sbhd
        assert position_ids is None
        max_seqlen, batch_size, nheads, headdim = q.shape
        q = q.view(-1, nheads, headdim)
    else:
        # thd
        total_seqlen, nheads, headdim = q.shape
        seq_num = len(cu_seqlens_q) - 1
        if position_ids is not None:
            assert position_ids.shape == (total_seqlen,)
    assert q.stride(-1) == 1
    assert cos.stride(-1) == 1
    assert sin.stride(-1) == 1
    assert headdim == nope_dim + emb_dim
    assert emb_dim % 4 == 0

    _launch_mla_rope_inplace(
        q,
        cos,
        sin,
        nope_dim,
        emb_dim,
        batch_size,
        seq_num,
        cu_seqlens_q,
        position_ids,
        cp_rank,
        cp_size,
        inverse=inverse,
        remove_interleaving=remove_interleaving,
    )
    if cu_seqlens_q is None:
        q = q.view(max_seqlen, batch_size, nheads, headdim)
    return q


def mla_rope_bwd_inplace(
    grad: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    nope_dim: int,
    emb_dim: int,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    cp_rank: int = 0,
    cp_size: int = 1,
    inverse: bool = False,
    remove_interleaving: bool = False,
    position_ids: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Apply the input gradient transform; may overwrite ``grad`` in place.

    Pass a private gradient buffer if another consumer needs the original values.
    """
    max_seqlen = None
    batch_size = None
    seq_num = None
    if cu_seqlens_q is None:
        max_seqlen, batch_size, nheads, headdim = grad.shape
        grad = grad.contiguous().view(-1, nheads, headdim)
    else:
        seq_num = len(cu_seqlens_q) - 1
        if position_ids is not None:
            grad = grad.contiguous()
    assert grad.stride(-1) == 1

    _launch_mla_rope_inplace(
        grad,
        cos,
        sin,
        nope_dim,
        emb_dim,
        batch_size,
        seq_num,
        cu_seqlens_q,
        position_ids,
        cp_rank,
        cp_size,
        inverse=inverse,
        remove_interleaving=remove_interleaving,
        backward=True,
    )
    if cu_seqlens_q is None:
        grad = grad.view(max_seqlen, batch_size, nheads, headdim)
    return grad


class _FusedMLARoPEInplace(torch.autograd.Function):
    """Compatibility wrapper for callers using automatic differentiation."""

    @staticmethod
    def forward(
        ctx,
        q,
        cos,
        sin,
        nope_dim,
        emb_dim,
        cu_seqlens_q,
        cp_rank,
        cp_size,
        rotary_interleaved=False,
        inverse=False,
        remove_interleaving=False,
        position_ids=None,
    ):
        # The Triton kernel mutates the input storage in place.  Mark the
        # original Function input dirty and return that same tensor below;
        # returning a view created by the SBHD reshape is not sufficient for
        # autograd's in-place bookkeeping.
        ctx.mark_dirty(q)
        mla_rope_fwd_inplace(
            q, cos, sin, nope_dim, emb_dim, cu_seqlens_q, cp_rank, cp_size,
            rotary_interleaved, inverse, remove_interleaving, position_ids,
        )
        ctx.save_for_backward(cos, sin, position_ids)
        ctx.rope_args = (nope_dim, emb_dim, cu_seqlens_q, cp_rank, cp_size, inverse, remove_interleaving)
        return q

    @staticmethod
    def backward(ctx, grad):
        cos, sin, position_ids = ctx.saved_tensors
        grad = mla_rope_bwd_inplace(grad, cos, sin, *ctx.rope_args, position_ids=position_ids)
        return grad, None, None, None, None, None, None, None, None, None, None, None


def fused_mla_rope_inplace(
    t: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    nope_dim: int,
    emb_dim: int,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    cp_rank: int = 0,
    cp_size: int = 1,
    rotary_interleaved: bool = False,
    inverse: bool = False,
    remove_interleaving: bool = False,
    position_ids: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Fused RoPE applied inplace to the trailing emb_dim elements of a tensor,
    leaving the first nope_dim elements unchanged.
    It supports both sbhd and thd input formats.

    When ``inverse=True`` the rotation is reversed, which is useful for
    undoing RoPE on the attention output.

    For the notations below, seq_len is the length of the sequence per batch for sbhd format,
    total_seq_len is the total length of the sequences for thd format.
    max_seq_len is the maximum length of the sequences in the input tensor.

    Args:
        t: [seq_len, batch_size, head_num, nope_dim + emb_dim]
            or [total_seq_len, head_num, nope_dim + emb_dim]
        cos/sin: [max_seq_len, 1, 1, emb_dim]
        cu_seqlens_q: [seq_num + 1] accumulated sequence lengths for thd format
        rotary_interleaved: whether to apply RoPE interleaved, only supports False for now
        inverse: if True, apply the inverse rotation
        remove_interleaving: if True, keep the output rotary tail interleaved;
            otherwise store the two components in separate halves
        position_ids: optional THD row positions. When supplied, these positions
            replace the built-in CP row-to-position mapping.

    Returns:
        t: inplace modified input tensor
    """
    return _FusedMLARoPEInplace.apply(
        t,
        cos,
        sin,
        nope_dim,
        emb_dim,
        cu_seqlens_q,
        cp_rank,
        cp_size,
        rotary_interleaved,
        inverse,
        remove_interleaving,
        position_ids,
    )
