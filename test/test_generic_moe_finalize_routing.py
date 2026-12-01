# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Correctness checks for moe_finalize_routing (BF16 and FP8 paths)."""

import pytest
import torch

pytest.importorskip("triton")

from boltops.utility import arch_info
from boltops.generic import build_src_to_dst, moe_finalize_routing


requires_gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or arch_info.get_arch() != "gfx938",
    reason="requires a BW1100 (gfx938)",
)


def _reference_finalize(fmt, data, scale, topk_weights, src_to_dst, *, bias=None, expert_ids=None,
                        residual=None, residual2=None):
    """Independent (non-Triton) per-token reference."""
    seq, topk = topk_weights.shape
    s2d = src_to_dst.view(seq, topk)
    rows = data.index_select(0, s2d.reshape(-1)).float()
    if fmt == "fp8":
        rows = rows * scale.index_select(0, s2d.reshape(-1))[:, None]
    rows = rows.view(seq, topk, -1)
    if bias is not None:
        rows = rows + bias[expert_ids.long()].float()
    out = (topk_weights.float()[:, :, None] * rows).sum(dim=1)
    if residual is not None:
        out = out + residual.float()
    if residual2 is not None:
        out = out + residual2.float()
    return out.to(torch.bfloat16)


@requires_gpu
@pytest.mark.parametrize("seq,topk,expert_num,hidden", [
    (5, 2, 4, 64),
    (129, 4, 8, 256),
])
def test_bf16_matches_reference(seq, topk, expert_num, hidden):
    torch.manual_seed(0)
    device = "cuda"
    topk_ids = torch.randint(0, expert_num, (seq, topk), dtype=torch.int64, device=device)
    src_to_dst = build_src_to_dst(topk_ids)
    data = torch.randn(seq * topk, hidden, dtype=torch.bfloat16, device=device)
    weights = torch.rand(seq, topk, device=device)

    out = moe_finalize_routing("bf16", data, None, weights, src_to_dst)
    out_ref = _reference_finalize("bf16", data, None, weights, src_to_dst)

    assert torch.allclose(out.float(), out_ref.float(), rtol=1e-2, atol=1e-2)


@requires_gpu
@pytest.mark.parametrize("seq,topk,expert_num,hidden", [
    (5, 2, 4, 64),
    (129, 4, 8, 256),
])
def test_fp8_matches_reference(seq, topk, expert_num, hidden):
    torch.manual_seed(0)
    device = "cuda"
    topk_ids = torch.randint(0, expert_num, (seq, topk), dtype=torch.int64, device=device)
    src_to_dst = build_src_to_dst(topk_ids)
    data_f = torch.randn(seq * topk, hidden, device=device)
    scale = data_f.abs().amax(dim=1).clamp(min=1e-12) / 448.0
    data = (data_f / scale[:, None]).to(torch.float8_e4m3fn)
    weights = torch.rand(seq, topk, device=device)

    out = moe_finalize_routing("fp8", data, scale, weights, src_to_dst)
    out_ref = _reference_finalize("fp8", data, scale, weights, src_to_dst)

    assert torch.allclose(out.float(), out_ref.float(), rtol=5e-2, atol=5e-2)


@requires_gpu
def test_unsupported_layout_falls_back_without_raising():
    """A non-unit-stride view must still produce a correct (fallback) result."""
    device = "cuda"
    seq, topk, hidden = 5, 2, 64
    topk_ids = torch.randint(0, 4, (seq, topk), dtype=torch.int64, device=device)
    src_to_dst = build_src_to_dst(topk_ids)
    data_wide = torch.randn(seq * topk, hidden * 2, dtype=torch.bfloat16, device=device)
    data = data_wide[:, ::2]  # stride(1) == 2, not supported by the fast kernel
    weights = torch.rand(seq, topk, device=device)

    out = moe_finalize_routing("bf16", data, None, weights, src_to_dst)
    out_ref = _reference_finalize("bf16", data, None, weights, src_to_dst)
    assert torch.allclose(out.float(), out_ref.float(), rtol=1e-2, atol=1e-2)


@requires_gpu
@pytest.mark.parametrize("fmt", ["bf16", "fp8"])
@pytest.mark.parametrize("with_bias,with_residual,with_residual2,strided", [
    (True, False, False, False),
    (False, True, False, False),
    (False, False, True, False),
    (True, True, True, False),
    (True, True, True, True),
])
def test_bias_and_residuals(fmt, with_bias, with_residual, with_residual2, strided):
    torch.manual_seed(724)
    device = "cuda"
    expert_ids = torch.tensor([[0, 1], [3, 0], [0, 4]], dtype=torch.int32, device=device)
    seq, topk = expert_ids.shape
    experts, hidden = 5, 65
    src_to_dst = build_src_to_dst(expert_ids)
    data = torch.randn(seq * topk, hidden, dtype=torch.bfloat16, device=device)
    weights = torch.rand(seq, topk, device=device)
    bias = None
    if with_bias:
        bias = torch.randn(experts, hidden * (2 if strided else 1), dtype=torch.bfloat16, device=device)
        if strided:
            bias = bias[:, ::2]
    residual = torch.randn(seq, hidden, dtype=torch.bfloat16, device=device) if with_residual else None
    residual2 = torch.randn(seq, hidden, dtype=torch.bfloat16, device=device) if with_residual2 else None
    inputs = dict(bias=bias, expert_ids=expert_ids if with_bias else None, residual=residual, residual2=residual2)

    scale = None
    if fmt == "fp8":
        scale = data.float().abs().amax(dim=1).clamp_min(1e-12) / 448
        data = (data.float() / scale[:, None]).to(torch.float8_e4m3fn)

    actual = moe_finalize_routing(fmt, data, scale, weights, src_to_dst, **inputs)
    expected = _reference_finalize(fmt, data, scale, weights, src_to_dst, **inputs)
    torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=requires_gpu)])
def test_build_src_to_dst_matches_stable_expert_order(device):
    topk_ids = torch.tensor([[2, 0], [1, 2], [0, 1]], device=device)
    # The grouped rows come from source slots [1, 4, 2, 5, 0, 3].
    expected = torch.tensor([4, 0, 2, 5, 1, 3], device=device)
    torch.testing.assert_close(build_src_to_dst(topk_ids), expected)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=requires_gpu)])
def test_empty_batch_returns_bf16_tensor(device):
    data = torch.empty((0, 64), dtype=torch.bfloat16, device=device)
    weights = torch.empty((0, 2), device=device)
    src_to_dst = torch.empty(0, dtype=torch.int64, device=device)

    actual = moe_finalize_routing("bf16", data, None, weights, src_to_dst)

    torch.testing.assert_close(actual, data)


@requires_gpu
@pytest.mark.bench
@pytest.mark.parametrize("tokens", [128, 2048])
@pytest.mark.parametrize("fmt", ["bf16", "fp8"])
@pytest.mark.parametrize("provider", ["torch", "boltops"])
def test_bench_moe_finalize_routing(tokens, fmt, provider, time_ms, bench_warmup, bench_repeat):
    torch.manual_seed(0)
    device = "cuda"
    topk, experts, hidden = 8, 16, 4096
    ids = torch.rand(tokens, experts, device=device).topk(topk, dim=1).indices
    mapping = ids.flatten().argsort(stable=True).argsort()
    data = torch.randn(tokens * topk, hidden, device=device, dtype=torch.bfloat16)
    weights = torch.rand(tokens, topk, device=device)
    bias = torch.randn(experts, hidden, device=device, dtype=torch.bfloat16)
    residual = torch.randn(tokens, hidden, device=device, dtype=torch.bfloat16)
    inputs = dict(bias=bias, expert_ids=ids, residual=residual)
    scale = None
    if fmt == "fp8":
        scale = data.float().abs().amax(dim=1).clamp_min(1e-12) / 448
        data = (data.float() / scale[:, None]).to(torch.float8_e4m3fn)

    op = _reference_finalize if provider == "torch" else moe_finalize_routing
    elapsed = time_ms(
        lambda: op(fmt, data, scale, weights, mapping, **inputs),
        bench_warmup, bench_repeat, use_graph=False, dtype=fmt,
    )
    print(f"FR {fmt} {provider}: tokens={tokens}, topk={topk}, E={experts}, H={hidden}, {elapsed:.4f} ms")
