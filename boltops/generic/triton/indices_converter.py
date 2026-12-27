# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
# Modified by Hygon Information Technology Co., Ltd., 2026.
# Upstream: https://github.com/NVIDIA/Megatron-LM/blob/def813820c15b7f15211fdfb0e8caa14d51677de/megatron/core/fusions/fused_indices_converter.py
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

"""Megatron-compatible conversion between MoE top-k slots and local experts."""

import math

import torch
import triton
import triton.language as tl


# Assign a block to a row([1,topk]), generate a local routing map([1,num_of_local_experts])
@triton.jit
def _indices_to_multihot_kernel(
    indices_ptr,
    probs_in_indices_ptr,
    multihot_indices_ptr,  # bool
    probs_in_multihot_ptr,
    position_map_ptr,
    num_of_local_experts: tl.constexpr,
    num_of_local_experts_next_power_of_2: tl.constexpr,
    topk: tl.constexpr,
    topk_next_power_of_2: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Triton kernel for converting indices to multihot representation."""
    # Prepare the [0, topk) row
    topk_row = tl.arange(0, topk_next_power_of_2)
    topk_row = tl.where(topk_row < topk, topk_row, -1)
    topk_row_mask = topk_row != -1
    # Prepare the [0, num_of_local_experts) row
    num_exp_row = tl.arange(0, num_of_local_experts_next_power_of_2)
    num_exp_row = tl.where(num_exp_row < num_of_local_experts, num_exp_row, -1)
    num_exp_row_mask = num_exp_row != -1

    # Load a [1, topk] row from the indices buffer
    row_idx = tl.program_id(0)
    indices_row = tl.load(indices_ptr + row_idx * topk + topk_row, mask=topk_row_mask)
    indices_row = tl.where(topk_row_mask, indices_row, -1)
    probs_row = tl.load(probs_in_indices_ptr + row_idx * topk + topk_row, mask=topk_row_mask)

    # Get the position of the each index in the indices_row, which is saved for backwards
    position_row = tl.where(indices_row != -1, topk_row, -1)
    # Mask of the valid indices
    mask = (indices_row != -1) & (indices_row < num_of_local_experts)

    row_idx_offset = row_idx * num_of_local_experts
    # Store to initialize
    tl.store(multihot_indices_ptr + row_idx_offset + num_exp_row, 0, mask=num_exp_row_mask)
    tl.store(probs_in_multihot_ptr + row_idx_offset + num_exp_row, 0, mask=num_exp_row_mask)
    tl.store(position_map_ptr + row_idx_offset + num_exp_row, -1, mask=num_exp_row_mask)
    # Use barrier to make sure the initialization is done
    tl.debug_barrier()
    # Store the indices and probs_in_indices
    tl.store(multihot_indices_ptr + row_idx_offset + indices_row, 1, mask)
    tl.store(probs_in_multihot_ptr + row_idx_offset + indices_row, probs_row, mask)
    # Store the position of the position_row for backwards
    tl.store(position_map_ptr + row_idx_offset + indices_row, position_row, mask)


# Assign a block to a row([1,topk]), generate a probs_indices([1,topk])
@triton.jit
def _multihot_to_indices_kernel(
    probs_in_multihot_ptr,
    position_map_ptr,
    probs_indices_ptr,
    num_of_local_experts: tl.constexpr,
    num_of_local_experts_next_power_of_2: tl.constexpr,
    topk: tl.constexpr,
    topk_next_power_of_2: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Triton kernel for converting multihot representation to indices."""
    # Prepare the [0, topk) row
    topk_row = tl.arange(0, topk_next_power_of_2)
    topk_row = tl.where(topk_row < topk, topk_row, -1)
    topk_row_mask = topk_row != -1
    # Prepare the [0, num_of_local_experts) row
    num_exp_row = tl.arange(0, num_of_local_experts_next_power_of_2)
    num_exp_row = tl.where(num_exp_row < num_of_local_experts, num_exp_row, -1)
    num_exp_row_mask = num_exp_row != -1

    # Load a [1, num_of_local_experts] row from the local routing map
    row_idx = tl.program_id(0)
    ptr_offset = row_idx * num_of_local_experts + num_exp_row
    probs_in_multihot_row = tl.load(probs_in_multihot_ptr + ptr_offset, mask=num_exp_row_mask)

    # Get the original position of the valid value in the the indices
    position_map_row = tl.load(position_map_ptr + ptr_offset, mask=num_exp_row_mask)
    position_map_row = tl.where(num_exp_row_mask, position_map_row, -1)
    mask = position_map_row != -1

    # Store to initialize
    tl.store(probs_indices_ptr + row_idx * topk + topk_row, 0, mask=topk_row_mask)
    # Use barrier to make sure the initialization is done
    tl.debug_barrier()
    # Restore the indices and probs_indices
    tl.store(probs_indices_ptr + row_idx * topk + position_map_row, probs_in_multihot_row, mask)


@triton.jit
def _indices_to_multihot_tiled_kernel(
    indices_ptr,
    probs_ptr,
    multihot_ptr,
    multihot_probs_ptr,
    saved_indices_ptr,
    num_tokens,
    num_experts: tl.constexpr,
    topk: tl.constexpr,
    BLOCK_TOPK: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    slots = tl.arange(0, BLOCK_TOPK)
    experts = tl.arange(0, num_experts)
    row_mask = rows[:, None] < num_tokens
    slot_mask = row_mask & (slots[None, :] < topk)
    src = rows[:, None] * topk + slots[None, :]
    indices = tl.load(indices_ptr + src, slot_mask, -1)
    indices = tl.where((indices >= 0) & (indices < num_experts), indices.to(tl.int32), -1)
    probs = tl.load(probs_ptr + src, slot_mask, 0)

    # Save a slot-to-expert map for backward (int8 is sufficient for this path).
    tl.store(saved_indices_ptr + src, indices, slot_mask)
    dst = rows[:, None] * num_experts + experts[None, :]
    tl.store(multihot_ptr + dst, 0, row_mask)
    tl.store(multihot_probs_ptr + dst, 0, row_mask)
    tl.debug_barrier()
    dst = rows[:, None] * num_experts + indices
    valid = slot_mask & (indices >= 0)
    tl.store(multihot_ptr + dst, 1, valid)
    tl.store(multihot_probs_ptr + dst, probs, valid)


@triton.jit
def _multihot_to_indices_gather_kernel(
    multihot_probs_ptr,
    saved_indices_ptr,
    probs_ptr,
    num_slots,
    num_experts: tl.constexpr,
    topk: tl.constexpr,
    BLOCK_SLOTS: tl.constexpr,
):
    slots = tl.program_id(0) * BLOCK_SLOTS + tl.arange(0, BLOCK_SLOTS)
    mask = slots < num_slots
    indices = tl.load(saved_indices_ptr + slots, mask, -1).to(tl.int32)
    src = (slots // topk) * num_experts + indices
    probs = tl.load(multihot_probs_ptr + src, mask & (indices >= 0), 0)
    tl.store(probs_ptr + slots, probs, mask)


def indices_to_multihot_fwd(
    indices: torch.Tensor, probs_indices: torch.Tensor, num_of_local_experts: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return the routing mask, multihot probabilities, and an opaque backward map."""
    num_of_tokens = indices.shape[0]
    assert (
        indices.shape == probs_indices.shape
    ), "indices and probs_indices must have the same shape"
    topk = indices.shape[1]
    multihot_indices = torch.empty(
        (num_of_tokens, num_of_local_experts), dtype=torch.bool, device=indices.device
    )
    probs_in_multihot = torch.empty(
        (num_of_tokens, num_of_local_experts), dtype=probs_indices.dtype, device=indices.device
    )
    # Tile the common routing shape; keep the single-row path for small launches.
    use_tiled = num_of_local_experts == 32 and topk == 6 and num_of_tokens >= 512
    if use_tiled:
        saved_indices = torch.empty((num_of_tokens, topk), dtype=torch.int8, device=indices.device)
        block_rows = 32
        _indices_to_multihot_tiled_kernel[(triton.cdiv(num_of_tokens, block_rows),)](
            indices,
            probs_indices,
            multihot_indices,
            probs_in_multihot,
            saved_indices,
            num_of_tokens,
            num_of_local_experts,
            topk,
            BLOCK_TOPK=triton.next_power_of_2(topk),
            BLOCK_ROWS=block_rows,
            num_warps=4,
        )
        return multihot_indices, probs_in_multihot, saved_indices

    position_map = torch.empty(
        (num_of_tokens, num_of_local_experts), dtype=torch.int32, device=indices.device
    )
    # Compute the next power of 2 for the topk and num_of_local_experts
    topk_next_power_of_2 = 2 ** int(math.ceil(math.log2(topk)))
    num_of_local_experts_next_power_of_2 = 2 ** int(math.ceil(math.log2(num_of_local_experts)))
    grid = (num_of_tokens,)
    _indices_to_multihot_kernel[grid](
        indices,
        probs_indices,
        multihot_indices,
        probs_in_multihot,
        position_map,
        num_of_local_experts,
        num_of_local_experts_next_power_of_2,
        topk,
        topk_next_power_of_2,
        BLOCK_SIZE=32,  # use only 1 warp per block
        num_warps=1,
    )
    return multihot_indices, probs_in_multihot, position_map


def indices_to_multihot_bwd(
    grad_probs_in_multihot: torch.Tensor, route_map: torch.Tensor, topk: int
) -> torch.Tensor:
    """Gather probability gradients from a map saved by ``indices_to_multihot_fwd``."""
    num_of_tokens, num_of_local_experts = grad_probs_in_multihot.shape
    # Initialize the gradient of the indices and probs_indices
    grad_probs_indices = torch.empty(
        (num_of_tokens, topk),
        dtype=grad_probs_in_multihot.dtype,
        device=grad_probs_in_multihot.device,
    )
    # if the grad_probs_in_multihot is all-one/all-zero,
    # overlapping stride will cause error without contiguous()
    grad_probs_in_multihot = grad_probs_in_multihot.contiguous()
    if route_map.dtype == torch.int8:
        num_slots = num_of_tokens * topk
        block_slots = 512
        _multihot_to_indices_gather_kernel[(triton.cdiv(num_slots, block_slots),)](
            grad_probs_in_multihot,
            route_map,
            grad_probs_indices,
            num_slots,
            num_of_local_experts,
            topk,
            BLOCK_SLOTS=block_slots,
            num_warps=4,
        )
        return grad_probs_indices

    # Compute the next power of 2 for the topk and num_of_local_experts
    topk_next_power_of_2 = 2 ** int(math.ceil(math.log2(topk)))
    num_of_local_experts_next_power_of_2 = 2 ** int(math.ceil(math.log2(num_of_local_experts)))

    grid = (num_of_tokens,)
    _multihot_to_indices_kernel[grid](
        grad_probs_in_multihot,
        route_map,
        grad_probs_indices,
        num_of_local_experts,
        num_of_local_experts_next_power_of_2,
        topk,
        topk_next_power_of_2,
        BLOCK_SIZE=32,  # use only 1 warp per block
        num_warps=1,
    )
    return grad_probs_indices


class IndicesToMultihot(torch.autograd.Function):
    """Compatibility wrapper for callers using automatic differentiation."""

    @staticmethod
    def forward(ctx, indices, probs_indices, num_of_local_experts):
        mask, probs, route_map = indices_to_multihot_fwd(indices, probs_indices, num_of_local_experts)
        ctx.save_for_backward(route_map)
        ctx.topk = indices.shape[1]
        return mask, probs

    @staticmethod
    def backward(ctx, _grad_mask, grad_probs_in_multihot):
        (route_map,) = ctx.saved_tensors
        return None, indices_to_multihot_bwd(grad_probs_in_multihot, route_map, ctx.topk), None


def fused_indices_to_multihot(
    indices: torch.Tensor, probs_indices: torch.Tensor, num_of_local_experts: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert MoE top-k indices and probabilities to a local multihot map and probabilities."""
    return IndicesToMultihot.apply(indices, probs_indices, num_of_local_experts)
