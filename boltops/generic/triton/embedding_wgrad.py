# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Modified by Hygon Information Technology Co., Ltd., 2026.
# Upstream: https://github.com/NVIDIA/Megatron-LM/blob/a747c1bf6a61ea9d0395ee8c33791f542bd947f6/megatron/core/fusions/fused_embedding_wgrad.py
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

"""Embedding weight gradient accumulated straight into ``main_grad``.

PyTorch's embedding backward builds a dense ``[num_embeddings, hidden]`` weight gradient
(zero-fill, then the rows of the tokens that occur), and Megatron's DDP hook then adds the whole
tensor into ``main_grad``. For a 129280 x 7168 vocabulary that is about 1 ms per embedding use,
nearly all of it on rows of tokens that do not occur. ``accumulate_embedding_wgrad`` adds only
the rows of the tokens that occur, with the same arithmetic, so ``main_grad`` gets the same
values:

* PyTorch's embedding backward (``embedding_dense_backward_cuda``, sort-based for more than 3072
  tokens) sorts the token ids together with their positions, sums each token's gradient rows in
  position order into fp32 partial sums of up to 10 rows (``NROWS_PER_THREAD``), adds the
  partial sums in order starting from 0, and rounds once to the gradient dtype.
* ``main_grad.add_(grad)`` adds that in fp32 and rounds to ``main_grad``'s dtype.

Rows of tokens that do not occur are left untouched instead of having 0 added to them.
"""

import torch
import triton
import triton.language as tl
from packaging.version import Version

_HAVE_TRITON = Version(triton.__version__) >= Version("3.0.0")

# PyTorch's embedding backward uses another kernel, with another summation order, for up to
# 3072 tokens (embedding_backward_feature_kernel).
MIN_TOKENS = 3073
# The tokens are sorted by a single Triton program.
MAX_TOKENS = 8192
# Rows per fp32 partial sum (NROWS_PER_THREAD of PyTorch's embedding_backward_cuda_kernel).
_NROWS = 10
_BLOCK_H = 1024


@triton.jit
def _max_fn(a, b):
    return tl.maximum(a, b)


@triton.jit
def _min_fn(a, b):
    return tl.minimum(a, b)


@triton.jit
def _sort_tokens_kernel(
    ids_ptr,
    sorted_ids_ptr,
    positions_ptr,
    run_start_ptr,
    run_end_ptr,
    long_runs_ptr,
    n,
    POS_BITS: tl.constexpr,
    NROWS: tl.constexpr,
    BLOCK: tl.constexpr,
    PACKED_RUNS: tl.constexpr = False,
):
    """Sort (token, position) pairs, encode run bounds, and list the runs longer than NROWS.

    Packed bounds encode only chunk starts, and long_runs[0] is the number of long runs.
    """
    offs = tl.arange(0, BLOCK)
    mask = offs < n
    ids = tl.load(ids_ptr + offs, mask=mask, other=0).to(tl.int32)
    key = tl.sort(tl.where(mask, (ids << POS_BITS) | offs, 0x7FFFFFFF))
    token = key >> POS_BITS
    tl.store(sorted_ids_ptr + offs, token, mask=mask)
    tl.store(positions_ptr + offs, key & ((1 << POS_BITS) - 1), mask=mask)
    if PACKED_RUNS:
        # Within each token, reverse the sorted slot order in the low bits. The prefix max
        # finds its first slot and the suffix min its last, with no global neighbor reload.
        pos_mask: tl.constexpr = (1 << POS_BITS) - 1
        bounds_key = tl.where(mask, (token << POS_BITS) | (pos_mask - offs), 0x7FFFFFFF)
        start = pos_mask - (tl.associative_scan(bounds_key, 0, _max_fn) & pos_mask)
        end = pos_mask - (tl.associative_scan(bounds_key, 0, _min_fn, reverse=True) & pos_mask)
        first = mask & (offs == start)
        # Only chunk starts carry metadata: the end slot and the long-run flag.
        active = (offs - start) % NROWS == 0
        info = end | tl.where(end - start >= NROWS, 1 << 30, 0)
        tl.store(run_end_ptr + offs, tl.where(active, info, -1), mask=mask)
    else:
        tl.debug_barrier()
        prev = tl.load(sorted_ids_ptr + offs - 1, mask=mask & (offs > 0), other=-1)
        nxt = tl.load(sorted_ids_ptr + offs + 1, mask=(offs + 1) < n, other=-1)
        first = mask & ((offs == 0) | (token != prev))
        last = mask & ((offs == n - 1) | (token != nxt))
        start = tl.associative_scan(tl.where(first, offs, 0), 0, _max_fn)
        end = tl.associative_scan(tl.where(last, offs, BLOCK), 0, _min_fn, reverse=True)
        tl.store(run_start_ptr + offs, start, mask=mask)
        tl.store(run_end_ptr + offs, end, mask=mask)
    is_long = first & (end - start >= NROWS)
    tl.store(long_runs_ptr + tl.cumsum(is_long.to(tl.int32), 0), offs, mask=is_long)
    tl.store(long_runs_ptr, tl.sum(is_long.to(tl.int32), 0))


@triton.jit
def _partial_sums_kernel(
    sorted_ids_ptr,
    positions_ptr,
    run_start_ptr,
    run_end_ptr,
    grad_ptr,
    main_grad_ptr,
    partial_ptr,
    hidden,
    grad_stride,
    main_grad_stride,
    NROWS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    PACKED_H: tl.constexpr = 0,
):
    """Sum NROWS-row chunks of every run in fp32; a run of at most NROWS rows is finished here."""
    i = tl.program_id(0)
    if PACKED_H:
        info = tl.load(run_end_ptr + i)
        active = info >= 0
    else:
        start = tl.load(run_start_ptr + i)
        active = (i - start) % NROWS == 0
    if active:
        if PACKED_H:
            end = info & ((1 << 30) - 1)
        else:
            end = tl.load(run_end_ptr + i)
        cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
        if PACKED_H:
            col_mask = cols < PACKED_H
        else:
            col_mask = cols < hidden
        acc = tl.zeros([BLOCK_H], dtype=tl.float32)
        for k in range(0, tl.minimum(NROWS, end - i + 1)):
            row = tl.load(positions_ptr + i + k).to(tl.int64)
            acc += tl.load(grad_ptr + row * grad_stride + cols, mask=col_mask, other=0.0).to(
                tl.float32
            )
        if PACKED_H:
            short_run = info < (1 << 30)
        else:
            short_run = end - start < NROWS
        if short_run:
            # The run's only partial sum: round it as the dense gradient row and add it.
            token = tl.load(sorted_ids_ptr + i).to(tl.int64)
            grad = (0.0 + acc).to(grad_ptr.dtype.element_ty)
            ptr = main_grad_ptr + token * main_grad_stride + cols
            main_grad = tl.load(ptr, mask=col_mask, other=0.0).to(tl.float32)
            tl.store(
                ptr,
                (main_grad + grad.to(tl.float32)).to(main_grad_ptr.dtype.element_ty),
                mask=col_mask,
            )
        else:
            if PACKED_H:
                partial_row = i.to(tl.int64) * PACKED_H
            else:
                partial_row = i.to(tl.int64) * hidden
            tl.store(partial_ptr + partial_row + cols, acc, mask=col_mask)


@triton.jit
def _sum_packed_long_runs(
    sorted_ids_ptr,
    run_end_ptr,
    long_runs_ptr,
    grad_ptr,
    main_grad_ptr,
    partial_ptr,
    run_count,
    main_grad_stride,
    NROWS: tl.constexpr,
    HIDDEN: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    # Column tiles are independent. A fixed grid visits only the actual work, without
    # reading the run count back to the CPU or changing the order of FP32 additions.
    tiles: tl.constexpr = triton.cdiv(HIDDEN, BLOCK_H)
    for work in range(tl.program_id(0), run_count * tiles, tl.num_programs(0)):
        run = work // tiles
        cols = (work % tiles) * BLOCK_H + tl.arange(0, BLOCK_H)
        col_mask = cols < HIDDEN
        i = tl.load(long_runs_ptr + run + 1)
        end = tl.load(run_end_ptr + i) & ((1 << 30) - 1)
        acc = tl.zeros([BLOCK_H], dtype=tl.float32)
        chunks = (end - i) // NROWS + 1
        for k in range(chunks):
            p = (i + k * NROWS).to(tl.int64) * HIDDEN + cols
            acc += tl.load(partial_ptr + p, mask=col_mask, other=0.0)
        token = tl.load(sorted_ids_ptr + i).to(tl.int64)
        grad = acc.to(grad_ptr.dtype.element_ty)
        ptr = main_grad_ptr + token * main_grad_stride + cols
        main_grad = tl.load(ptr, mask=col_mask, other=0.0).to(tl.float32)
        tl.store(
            ptr, (main_grad + grad.to(tl.float32)).to(main_grad_ptr.dtype.element_ty), mask=col_mask
        )


@triton.jit
def _long_run_sums_kernel(
    sorted_ids_ptr,
    run_end_ptr,
    long_runs_ptr,
    grad_ptr,
    main_grad_ptr,
    partial_ptr,
    hidden,
    main_grad_stride,
    NROWS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    PACKED_H: tl.constexpr = 0,
):
    """Add the partial sums of a run longer than NROWS rows in order, round, add to main_grad."""
    run_count = tl.load(long_runs_ptr)
    if PACKED_H:
        # Up to 24 runs fit in one pass of 384 programs at 16 tiles per run (4096 / 256).
        # Prefer wider tiles as run count grows to keep the loop over tiles short.
        if run_count <= 24:
            _sum_packed_long_runs(
                sorted_ids_ptr,
                run_end_ptr,
                long_runs_ptr,
                grad_ptr,
                main_grad_ptr,
                partial_ptr,
                run_count,
                main_grad_stride,
                NROWS,
                PACKED_H,
                256,
            )
        else:
            _sum_packed_long_runs(
                sorted_ids_ptr,
                run_end_ptr,
                long_runs_ptr,
                grad_ptr,
                main_grad_ptr,
                partial_ptr,
                run_count,
                main_grad_stride,
                NROWS,
                PACKED_H,
                BLOCK_H,
            )
        return
    run = tl.program_id(0)
    if run < run_count:
        i = tl.load(long_runs_ptr + 1 + run)
        end = tl.load(run_end_ptr + i)
        cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
        col_mask = cols < hidden
        acc = tl.zeros([BLOCK_H], dtype=tl.float32)
        for p in range(i, end + 1, NROWS):
            acc += tl.load(partial_ptr + p.to(tl.int64) * hidden + cols, mask=col_mask, other=0.0)
        token = tl.load(sorted_ids_ptr + i).to(tl.int64)
        grad = acc.to(grad_ptr.dtype.element_ty)
        ptr = main_grad_ptr + token * main_grad_stride + cols
        main_grad = tl.load(ptr, mask=col_mask, other=0.0).to(tl.float32)
        tl.store(
            ptr, (main_grad + grad.to(tl.float32)).to(main_grad_ptr.dtype.element_ty), mask=col_mask
        )


def _position_bits(num_tokens: int) -> int:
    return max(1, (num_tokens - 1).bit_length())


def can_accumulate_embedding_wgrad(
    ids: torch.Tensor, grad: torch.Tensor, main_grad: torch.Tensor
) -> bool:
    """Whether ``accumulate_embedding_wgrad`` supports these tensors.

    It requires Triton, between ``MIN_TOKENS`` and ``MAX_TOKENS`` tokens, bf16 or fp32 gradient
    and ``main_grad`` on the GPU, and a token id and position that pack into 31 bits.
    """
    num_tokens = ids.numel()
    return (
        _HAVE_TRITON
        and MIN_TOKENS <= num_tokens <= MAX_TOKENS
        and ids.dtype in (torch.int32, torch.int64)
        and grad.is_cuda
        and grad.dtype in (torch.bfloat16, torch.float32)
        and main_grad.dtype in (torch.bfloat16, torch.float32)
        and main_grad.dim() == 2
        and main_grad.stride(-1) == 1
        and grad.shape[-1] == main_grad.shape[-1]
        and (main_grad.shape[0] - 1).bit_length() + _position_bits(num_tokens) <= 31
    )


def accumulate_embedding_wgrad(
    ids: torch.Tensor, grad: torch.Tensor, main_grad: torch.Tensor
) -> None:
    """``main_grad += embedding_dense_backward(grad, ids)``, touching only the rows of ``ids``.

    Args:
        ids: token ids of the embedding lookup, ``num_tokens`` elements.
        grad: gradient of the lookup's output, ``[*ids.shape, hidden]``.
        main_grad: ``[num_embeddings, hidden]`` buffer the weight gradient is added to.

    Requires ``can_accumulate_embedding_wgrad(ids, grad, main_grad)``.
    """
    num_tokens = ids.numel()
    hidden = grad.shape[-1]
    grad_rows = grad.reshape(num_tokens, hidden)
    if grad_rows.stride(-1) != 1:
        grad_rows = grad_rows.contiguous()
    device = grad.device
    packed_runs = (
        hidden == 4096 and grad_rows.dtype == torch.bfloat16 and main_grad.dtype == torch.float32
    )
    packed_h = hidden if packed_runs else 0
    sorted_ids = torch.empty(num_tokens, dtype=torch.int32, device=device)
    positions = torch.empty(num_tokens, dtype=torch.int32, device=device)
    run_start = None if packed_runs else torch.empty(num_tokens, dtype=torch.int32, device=device)
    run_end = torch.empty(num_tokens, dtype=torch.int32, device=device)
    max_long_runs = num_tokens // (_NROWS + 1) + 1
    long_runs = torch.empty(max_long_runs + 1, dtype=torch.int32, device=device)
    _sort_tokens_kernel[(1,)](
        ids.reshape(-1).contiguous(),
        sorted_ids,
        positions,
        run_start,
        run_end,
        long_runs,
        num_tokens,
        POS_BITS=_position_bits(num_tokens),
        NROWS=_NROWS,
        BLOCK=triton.next_power_of_2(num_tokens),
        PACKED_RUNS=packed_runs,
        num_warps=16,
    )
    partial = torch.empty(num_tokens, hidden, dtype=torch.float32, device=device)
    col_blocks = triton.cdiv(hidden, _BLOCK_H)
    # A full-width tile avoids repeating the per-chunk work across four CTAs.
    partial_block_h = hidden if packed_runs else _BLOCK_H
    _partial_sums_kernel[(num_tokens, triton.cdiv(hidden, partial_block_h))](
        sorted_ids,
        positions,
        run_start,
        run_end,
        grad_rows,
        main_grad,
        partial,
        hidden,
        grad_rows.stride(0),
        main_grad.stride(0),
        NROWS=_NROWS,
        BLOCK_H=partial_block_h,
        PACKED_H=packed_h,
        num_warps=4,
    )
    long_grid = (384,) if packed_runs else (max_long_runs, col_blocks)
    _long_run_sums_kernel[long_grid](
        sorted_ids,
        run_end,
        long_runs,
        grad_rows,
        main_grad,
        partial,
        hidden,
        main_grad.stride(0),
        NROWS=_NROWS,
        BLOCK_H=_BLOCK_H,
        PACKED_H=packed_h,
        num_warps=1 if packed_runs else 4,
    )
