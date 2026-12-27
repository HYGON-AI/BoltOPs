# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT
"""MoE routing conversion: bitwise correctness and model-size timing."""

import pytest
import torch

from boltops.generic import (
    fused_indices_to_multihot,
    indices_to_multihot_bwd,
    indices_to_multihot_fwd,
)


@pytest.fixture
def device():
    pytest.importorskip("triton")
    if not torch.cuda.is_available():
        pytest.skip("CUDA/HIP device is required")
    return torch.device("cuda", torch.cuda.current_device())


def _make_indices(num_tokens, num_experts, topk, dtype, device, rng):
    scores = torch.rand(num_tokens, num_experts, device=device, generator=rng)
    indices = scores.topk(topk, dim=1).indices.to(dtype)
    dropped = torch.rand(indices.shape, device=device, generator=rng) < 0.5
    if num_tokens:
        dropped[0] = True
    if num_tokens > 1:
        dropped[1] = False
    return indices.masked_fill_(dropped, -1)


@pytest.mark.parametrize(
    "num_tokens,num_experts,topk",
    [
        (0, 32, 6),
        (1, 32, 6),
        (511, 32, 6),
        (512, 32, 6),
        (513, 32, 6),
        (10122, 32, 6),
        (31111, 32, 6),
        (1025, 31, 6),
        (1025, 32, 8),
    ],
)
@pytest.mark.parametrize(
    "prob_dtype,id_dtype,bit_dtype,inf",
    [
        pytest.param(torch.float32, torch.int64, torch.int32, 0x7F800000, id="fp32-i64"),
        pytest.param(torch.float16, torch.int32, torch.int16, 0x7C00, id="fp16-i32"),
        pytest.param(torch.bfloat16, torch.int64, torch.int16, 0x7F80, id="bf16-i64"),
    ],
)
@pytest.mark.parametrize("explicit", [False, True], ids=["autograd", "explicit"])
def test_indices_to_multihot_bitwise(
    device, num_tokens, num_experts, topk, prob_dtype, id_dtype, bit_dtype, inf, explicit
):
    rng = torch.Generator(device=device).manual_seed(17)
    indices = _make_indices(num_tokens, num_experts, topk, id_dtype, device, rng)
    bit_range = torch.iinfo(bit_dtype)
    prob_bits = torch.randint(
        bit_range.min,
        bit_range.max + 1,
        indices.shape,
        dtype=bit_dtype,
        device=device,
        generator=rng,
    )
    grad_bits = torch.randint(
        bit_range.min,
        bit_range.max + 1,
        (num_experts, num_tokens),
        dtype=bit_dtype,
        device=device,
        generator=rng,
    ).T
    if num_tokens > 1:
        # Row 1 has no dropped slots. Explicitly exercise signed zero,
        # subnormals, and Inf/NaN payloads in both directions.
        payloads = torch.tensor([bit_range.min, 1, inf, inf + 1], dtype=bit_dtype, device=device)
        prob_bits[1, :4] = payloads
        grad_bits[1, indices[1, :4].long()] = payloads

    rows, slots = (indices != -1).nonzero(as_tuple=True)
    experts = indices[rows, slots].long()
    expected_mask = torch.zeros((num_tokens, num_experts), dtype=torch.bool, device=device)
    expected_probs = torch.zeros_like(grad_bits)
    expected_grad = torch.zeros_like(prob_bits)
    expected_mask[rows, experts] = True
    expected_probs[rows, experts] = prob_bits[rows, slots]
    expected_grad[rows, slots] = grad_bits[rows, experts]

    probs = prob_bits.view(prob_dtype).requires_grad_(True)
    if explicit:
        mask, dense, route_map = indices_to_multihot_fwd(indices, probs, num_experts)
        assert dense.grad_fn is None
    else:
        mask, dense = fused_indices_to_multihot(indices, probs, num_experts)
    assert mask.dtype == torch.bool and not mask.requires_grad
    assert dense.dtype == prob_dtype
    assert torch.equal(mask, expected_mask)
    assert torch.equal(dense.view(bit_dtype), expected_probs)

    # The backward map must reflect the forward, not reread mutated input IDs.
    indices.fill_(-1)
    if explicit:
        grad_probs = indices_to_multihot_bwd(grad_bits.view(prob_dtype), route_map, topk)
    else:
        (grad_probs,) = torch.autograd.grad(dense, probs, grad_bits.view(prob_dtype))
    assert grad_probs.dtype == prob_dtype
    assert torch.equal(grad_probs.view(bit_dtype), expected_grad)


@pytest.mark.bench
@pytest.mark.parametrize("num_tokens", [10122, 18015, 31111])
@pytest.mark.parametrize("direction", ["fwd", "bwd"])
def test_bench_triton_indices_converter(
    device, num_tokens, direction, time_ms, bench_warmup, bench_repeat
):
    num_experts, topk = 32, 6
    rng = torch.Generator(device=device).manual_seed(17)
    indices = _make_indices(num_tokens, num_experts, topk, torch.int64, device, rng)
    probs = torch.rand(indices.shape, device=device, generator=rng, requires_grad=True)

    if direction == "fwd":

        def run():
            return fused_indices_to_multihot(indices, probs, num_experts)

    else:
        grad = torch.rand((num_tokens, num_experts), device=device, generator=rng)
        dense = None

        def run():
            nonlocal dense
            # Build the autograd graph once on the timing helper's warmup stream,
            # not the default stream, so backward can be captured on HIP.
            if dense is None:
                _, dense = fused_indices_to_multihot(indices, probs, num_experts)
            return torch.autograd.grad(dense, probs, grad, retain_graph=True)

    us = time_ms(run, bench_warmup, bench_repeat, dtype="fp32") * 1000
    print(
        f"indices_converter {direction}: tokens={num_tokens}, experts={num_experts}, "
        f"topk={topk}: {us:.2f} us"
    )
