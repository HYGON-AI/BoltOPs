# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT
"""Megatron-compatible embedding wgrad correctness and model-size timing."""

import pytest
import torch

from boltops.generic import accumulate_embedding_wgrad, can_accumulate_embedding_wgrad


@pytest.fixture
def device():
    pytest.importorskip("triton", minversion="3.0")
    if not torch.cuda.is_available():
        pytest.skip("CUDA/HIP device is required")
    return torch.device("cuda", torch.cuda.current_device())


def _ids(tokens, repeats, dtype, device):
    group_counts = torch.full((repeats,), 19, dtype=torch.int64)
    group_counts[0] = 111
    repeated = torch.repeat_interleave(torch.arange(repeats), group_counts)
    short = torch.arange(repeats, repeats + tokens - repeated.numel())
    order = torch.randperm(tokens, generator=torch.Generator().manual_seed(123))
    return torch.cat((repeated, short))[order].to(device=device, dtype=dtype)


def test_cpu_tensors_are_not_supported():
    assert not can_accumulate_embedding_wgrad(
        ids=torch.zeros(4096, dtype=torch.int64),
        grad=torch.empty(4096, 1),
        main_grad=torch.empty(1, 1),
    )


@pytest.mark.parametrize("tokens", [3072, 8193])
def test_token_count_outside_supported_range(device, tokens):
    ids = torch.zeros(tokens, dtype=torch.int64, device=device)
    grad = torch.empty(tokens, 16, dtype=torch.bfloat16, device=device)
    main_grad = torch.empty(1, 16, dtype=torch.float32, device=device)
    assert not can_accumulate_embedding_wgrad(ids, grad, main_grad)


@pytest.mark.parametrize(
    "tokens,hidden,repeats,ids_dtype,grad_dtype,out_dtype",
    [
        pytest.param(
            4096, 4096, 4, torch.int64, torch.bfloat16, torch.float32, id="packed-few-long"
        ),
        pytest.param(
            4096, 4096, 32, torch.int32, torch.bfloat16, torch.float32, id="packed-many-long"
        ),
        pytest.param(
            3073, 4096, 4, torch.int32, torch.bfloat16, torch.float32, id="packed-min-tokens"
        ),
        pytest.param(
            4097, 4096, 32, torch.int64, torch.bfloat16, torch.float32, id="packed-next-sort-tile"
        ),
        pytest.param(
            8192, 4096, 32, torch.int64, torch.bfloat16, torch.float32, id="packed-max-tokens"
        ),
        pytest.param(
            8192, 129, 32, torch.int64, torch.float32, torch.bfloat16, id="generic"
        ),
    ],
)
def test_accumulate_matches_aten(device, tokens, hidden, repeats, ids_dtype, grad_dtype, out_dtype):
    torch.manual_seed(123)
    ids = _ids(tokens, repeats, ids_dtype, device)
    if tokens % 2 == 0:
        ids = ids.view(2, -1)
    strided_ids = torch.empty((*ids.shape, 2), dtype=ids_dtype, device=device)[..., 0]
    ids = strided_ids.copy_(ids)
    # Exercise input normalization and padded main_grad rows through the public API.
    vocab = tokens + 1
    actual = torch.randn(vocab, hidden + 8, dtype=out_dtype, device=device)[:, :hidden]
    actual[-1].fill_(-0.0)
    expected = actual.clone()
    for _ in range(2):
        grad = torch.randn(hidden, *ids.shape, dtype=grad_dtype, device=device).movedim(0, -1)
        assert can_accumulate_embedding_wgrad(ids, grad, actual)
        dense = torch.ops.aten.embedding_dense_backward(grad, ids, vocab, -1, False)
        # The upstream Triton kernel adds in FP32 before rounding to main_grad.dtype.
        expected[:-1].copy_(expected[:-1].float() + dense[:-1].float())
        assert accumulate_embedding_wgrad(ids=ids, grad=grad, main_grad=actual) is None
        assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))


@pytest.mark.bench
@pytest.mark.parametrize("num_tokens,hidden,vocab_size", [(4096, 4096, 129280)])
@pytest.mark.parametrize("repeats", [4, 32], ids=["few-long", "many-long"])
def test_bench_embedding_wgrad(
    device, num_tokens, hidden, vocab_size, repeats, time_ms, bench_warmup, bench_repeat
):
    ids = _ids(num_tokens, repeats, torch.int64, device)
    grad = torch.randn(num_tokens, hidden, device=device, dtype=torch.bfloat16)
    main_grad = torch.zeros(vocab_size, hidden, device=device, dtype=torch.float32)
    assert can_accumulate_embedding_wgrad(ids, grad, main_grad)

    def run():
        accumulate_embedding_wgrad(ids, grad, main_grad)

    us = time_ms(run, bench_warmup, bench_repeat, dtype="bf16") * 1000
    print(
        f"embedding_wgrad: tokens={num_tokens}, hidden={hidden}, long_runs={repeats}: {us:.2f} us"
    )
