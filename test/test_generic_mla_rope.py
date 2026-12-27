# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT
"""Correctness and model-size kernel timings for inplace MLA RoPE."""

import pytest
import torch

from boltops.generic import fused_mla_rope_inplace, mla_rope_bwd_inplace, mla_rope_fwd_inplace


@pytest.fixture
def device():
    pytest.importorskip("triton")
    if not torch.cuda.is_available():
        pytest.skip("CUDA/HIP device is required")
    return torch.device("cuda", torch.cuda.current_device())


@pytest.mark.parametrize("packed", [False, True], ids=["sbhd", "thd-cp2"])
@pytest.mark.parametrize("explicit", [False, True], ids=["autograd", "explicit"])
def test_mla_rope_inplace_reference(device, packed, explicit):
    emb_dim, nope_dim = 16, 8
    if packed:
        shape, dtype = (13, 3, 24), torch.float16
        bounds = torch.tensor([0, 0, 8, 24], dtype=torch.int32, device=device)
        # Two nonempty packed sequences, CP rank 1 of 2, and one padding row.
        positions = torch.tensor([2, 3, 4, 5, 4, 5, 6, 7, 8, 9, 10, 11, 0], device=device)
    else:
        shape, dtype = (7, 2, 3, 24), torch.float32
        bounds = None
        positions = torch.arange(7, device=device)[:, None].expand(7, 2)

    rng = torch.Generator(device=device).manual_seed(17)

    def data(shape):
        # Exact products and sums in either dtype; no tolerance or contraction dependence.
        return torch.randint(-3, 4, shape, device=device, generator=rng).to(dtype) * 0.25

    x_leaf = data(shape).requires_grad_(True)
    # The autograd wrapper is intentionally in-place.  As with the Megatron
    # call site, the tensor passed to it is a non-leaf activation.
    x = x_leaf + 0
    dy = data(shape)
    cos, sin = data((12, 1, 1, emb_dim)), data((12, 1, 1, emb_dim))

    ref = x.detach().clone().requires_grad_(True)
    left, right = ref[..., nope_dim::2], ref[..., nope_dim + 1::2]
    cos_l, cos_r = cos[:, 0, 0][positions].unsqueeze(-2).chunk(2, dim=-1)
    sin_l, sin_r = sin[:, 0, 0][positions].unsqueeze(-2).chunk(2, dim=-1)
    if packed:
        sin_l, sin_r = -sin_l, -sin_r
    out_l, out_r = left * cos_l - right * sin_l, left * sin_r + right * cos_r
    tail = torch.stack((out_l, out_r), dim=-1).flatten(-2) if packed else torch.cat((out_l, out_r), dim=-1)
    expected = torch.cat((ref[..., :nope_dim], tail), dim=-1)
    (expected_grad,) = torch.autograd.grad(expected, ref, dy)

    options = dict(
        cu_seqlens_q=bounds, cp_rank=int(packed), cp_size=2 if packed else 1,
        inverse=packed, remove_interleaving=packed,
    )
    forward = mla_rope_fwd_inplace if explicit else fused_mla_rope_inplace
    y = forward(x.detach() if explicit else x, cos, sin, nope_dim, emb_dim, **options)
    assert y.data_ptr() == x.data_ptr()
    torch.testing.assert_close(y, expected, rtol=0, atol=0)
    if explicit:
        private_grad = dy.clone()
        dx = mla_rope_bwd_inplace(private_grad, cos, sin, nope_dim, emb_dim, **options)
        assert dx.data_ptr() == private_grad.data_ptr()
    else:
        (dx,) = torch.autograd.grad(y, x_leaf, dy)
    torch.testing.assert_close(dx, expected_grad, rtol=0, atol=0)


def _metadata(tokens, sequences, explicit_positions, device):
    step = (tokens - 5) // (sequences - 1)
    bounds = torch.tensor([0] + [i * step for i in range(sequences)], device=device, dtype=torch.int32)
    positions = torch.arange(tokens, device=device, dtype=torch.int32) % 256 if explicit_positions else None
    return bounds, positions, max(step, 256)


@pytest.mark.parametrize(
    "tokens,heads,width,sequences,explicit_positions,offset,rows",
    [
        (2559, 1, 128, 16, False, 0, 8),
        (2560, 1, 128, 16, False, 0, 32),
        (4097, 1, 256, 24, False, 0, 32),
        (4097, 1, 256, 24, False, 1, 8),
        (8192, 1, 256, 32, False, 0, 32),
        (513, 64, 128, 4, True, 0, None),
    ],
)
def test_mla_rope_bf16_close(
    device, monkeypatch, tokens, heads, width, sequences, explicit_positions, offset, rows
):
    if torch.version.hip is None:
        pytest.skip("BF16 numerical equivalence is verified against the generic HIP lowering")
    from boltops.generic.triton import mla_rope

    emb_dim, nope_dim = 64, width - 64
    shape = (tokens, heads, width)
    bounds, positions, steps = _metadata(tokens, sequences, explicit_positions, device)
    rng = torch.Generator(device=device).manual_seed(417)

    def raw(shape, offset=0):
        # Keep the tolerance test finite. Arbitrary BF16 payloads can contain
        # NaN/Inf, whose propagation may legitimately differ across compiler
        # contraction lowerings and cannot be meaningfully compared by rtol.
        values = torch.randint(
            -1024, 1025, (offset + torch.Size(shape).numel(),),
            device=device, generator=rng, dtype=torch.int32,
        ).to(torch.float32).div_(16)
        return values.to(torch.bfloat16)[offset:].view(shape)

    numel = torch.Size(shape).numel()
    x_storage = raw((offset + numel,))
    dy_storage = raw((offset + numel,))
    x_leaf = x_storage.requires_grad_(True)
    # Keep the original offset while making the view a non-leaf activation.
    x = x_leaf.clone()[offset:].view(shape)
    dy = dy_storage[offset:].view(shape)
    cos, sin = raw((steps, 64)), raw((steps, 64))

    def copy(t):
        return t.new_empty(t.numel() + offset)[offset:].view_as(t).copy_(t)

    ref, ref_grad = copy(x), copy(dy)
    # Untuned kernel, with a fixed reference launch. No autotuning decisions enter the comparison.
    block = 64 if heads == 64 else 8
    for kernel, t in (
        (mla_rope._mla_rope_fwd_inplace_kernel, ref),
        (mla_rope._mla_rope_bwd_inplace_kernel, ref_grad),
    ):
        kernel[(tokens, 1)](
            t, cos, sin, nope_dim, emb_dim, heads, None, sequences, bounds, positions,
            t.stride(0), t.stride(1), cos.stride(0), sin.stride(0), 0, 1,
            INVERSE=True, REMOVE_INTERLEAVING=True, BLOCK_H=block, num_warps=4,
        )

    launches = []
    if rows is not None:
        single = mla_rope._mla_rope_single_head_inplace_kernel
        run = single.run

        def trace(*args, **kwargs):
            launches.append((kwargs["BACKWARD"], kwargs["BLOCK_ROWS"], kwargs["num_warps"]))
            return run(*args, **kwargs)

        monkeypatch.setattr(single, "run", trace)

    y = fused_mla_rope_inplace(
        x, cos, sin, nope_dim, emb_dim, cu_seqlens_q=bounds, inverse=True,
        remove_interleaving=True, position_ids=positions,
    )
    # Different Triton/DTK versions can choose different BF16 contraction
    # lowering for otherwise equivalent launch configurations.  Check the
    # numerical result here instead of requiring identical BF16 payloads.
    torch.testing.assert_close(y.float(), ref.float(), rtol=2e-2, atol=2e-2, equal_nan=True)
    (dx_storage,) = torch.autograd.grad(y, x_leaf, dy)
    dx = dx_storage[offset:].view(shape)
    torch.testing.assert_close(
        dx.float(), ref_grad.float(), rtol=2e-2, atol=2e-2, equal_nan=True
    )
    if rows is not None:
        assert launches[0] == (False, rows, 4)
        assert launches[1][0] is True and launches[1][2] == 4


@pytest.mark.bench
@pytest.mark.parametrize(
    "tokens,heads,width,sequences,explicit_positions",
    [(4096, 1, 512, 18, False), (4096, 64, 128, 4, True), (4096, 64, 512, 18, False)],
)
@pytest.mark.parametrize("direction", ["fwd", "bwd"])
def test_bench_triton_mla_rope(
    device, tokens, heads, width, sequences, explicit_positions, direction,
    time_ms, bench_warmup, bench_repeat,
):
    from boltops.generic.triton.mla_rope import _launch_mla_rope_inplace

    bounds, positions, steps = _metadata(tokens, sequences, explicit_positions, device)
    x = torch.randn((tokens, heads, width), device=device, dtype=torch.bfloat16)
    # An exact 90-degree rotation keeps replayed inplace inputs bounded.
    cos = x.new_zeros((steps, 64))
    sin = x.new_ones((steps, 64))

    def run():
        _launch_mla_rope_inplace(
            x, cos, sin, width - 64, 64, None, sequences, bounds, positions, 0, 1,
            inverse=False, remove_interleaving=True, backward=direction == "bwd",
        )

    us = time_ms(run, bench_warmup, bench_repeat, dtype="bf16") * 1000
    print(f"MLA RoPE {direction} [{tokens}, {heads}, {width}]: {us:.2f} us")
