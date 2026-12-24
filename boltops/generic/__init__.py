# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT
"""Public interfaces for the Generic operator family.

Operators without a dedicated subpackage declare their public signatures here
and lazily import the Triton implementation (matching the GEMM / MoE family
convention). The causal_conv1d family is re-exported lazily from
``boltops.generic.triton.causal_conv1d`` via :func:`__getattr__`: the
signatures live in one place (``api.py`` / ``sglang.py`` / ``vllm.py``), so
they cannot drift from the implementation, and ``import boltops.generic``
still works without Triton installed (it is an optional dependency).
"""

from __future__ import annotations

from typing import Optional

import torch


def accumulate_embedding_wgrad(
    ids: torch.Tensor, grad: torch.Tensor, main_grad: torch.Tensor
) -> None:
    """Accumulate into ``main_grad`` in place; requires ``can_accumulate_embedding_wgrad``."""
    from boltops.generic.triton.embedding_wgrad import accumulate_embedding_wgrad as impl

    return impl(ids, grad, main_grad)


def attn_res(
    prefix: torch.Tensor,
    blocks: torch.Tensor,
    norm_weight: torch.Tensor,
    qk_weight: torch.Tensor,
    num_blocks: int,
    eps: float,
) -> torch.Tensor:
    """Normalize, score, and mix residual sources with one Triton kernel."""
    from boltops.generic.triton.attn_res import attn_res as impl

    return impl(prefix, blocks, norm_weight, qk_weight, num_blocks, eps)


def can_accumulate_embedding_wgrad(
    ids: torch.Tensor, grad: torch.Tensor, main_grad: torch.Tensor
) -> bool:
    """Return whether the Megatron-compatible Triton path supports these tensors."""
    try:
        from boltops.generic.triton.embedding_wgrad import can_accumulate_embedding_wgrad as impl
    except ImportError:
        return False

    return impl(ids, grad, main_grad)


def fused_indices_to_multihot(
    indices: torch.Tensor, probs_indices: torch.Tensor, num_of_local_experts: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert MoE top-k IDs and probabilities to local multihot routing and probabilities."""
    from boltops.generic.triton.indices_converter import fused_indices_to_multihot as impl

    return impl(indices, probs_indices, num_of_local_experts)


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
    """Apply RoPE to the trailing ``emb_dim`` elements in place, with autograd."""
    from boltops.generic.triton.mla_rope import fused_mla_rope_inplace as impl

    return impl(
        t, cos, sin, nope_dim, emb_dim, cu_seqlens_q, cp_rank, cp_size,
        rotary_interleaved, inverse, remove_interleaving, position_ids,
    )


def indices_to_multihot_fwd(
    indices: torch.Tensor, probs_indices: torch.Tensor, num_of_local_experts: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return the routing mask, multihot probabilities, and an opaque backward map."""
    from boltops.generic.triton.indices_converter import indices_to_multihot_fwd as impl

    return impl(indices, probs_indices, num_of_local_experts)


def indices_to_multihot_bwd(
    grad_probs_in_multihot: torch.Tensor, route_map: torch.Tensor, topk: int
) -> torch.Tensor:
    """Gather probability gradients using the forward's opaque map and original ``topk``."""
    from boltops.generic.triton.indices_converter import indices_to_multihot_bwd as impl

    return impl(grad_probs_in_multihot, route_map, topk)


def mla_rope_fwd_inplace(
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
    """Apply MLA RoPE in place, without creating an autograd node."""
    from boltops.generic.triton.mla_rope import mla_rope_fwd_inplace as impl

    return impl(
        t, cos, sin, nope_dim, emb_dim, cu_seqlens_q, cp_rank, cp_size,
        rotary_interleaved, inverse, remove_interleaving, position_ids,
    )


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
    """Apply the input gradient transform; pass private storage for ``grad`` if shared."""
    from boltops.generic.triton.mla_rope import mla_rope_bwd_inplace as impl

    return impl(
        grad, cos, sin, nope_dim, emb_dim, cu_seqlens_q, cp_rank, cp_size,
        inverse, remove_interleaving, position_ids,
    )


def hc_combine_norm(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection_logits: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    hc_count: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused HyperConnection gated-residual combine + grouped Gemma RMSNorm."""
    from boltops.generic.triton.hc_combine import hc_combine_norm as impl

    return impl(
        residual, block_output, injection_logits, norm_weight, eps, hc_count
    )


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
    """Fused HyperConnection gated-residual ``combine_and_mix``."""
    from boltops.generic.triton.hc_combine import hc_combine_and_mix as impl

    return impl(
        block_output,
        hidden_states,
        prev_injection,
        norm_weight,
        w_down_inject,
        w_up,
        eps=eps,
        hc_count=hc_count,
        use_combine=use_combine,
        out_hidden_states=out_hidden_states,
        out_block_input=out_block_input,
        out_new_injection=out_new_injection,
    )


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
    """Fused HyperConnection gated-residual ``mix``."""
    from boltops.generic.triton.hc_combine import hc_mix as impl

    return impl(
        hidden_states,
        norm_weight,
        w_down_inject,
        w_up,
        eps=eps,
        hc_count=hc_count,
        use_combine=use_combine,
        out_block_input=out_block_input,
        out_new_injection=out_new_injection,
    )


def fused_mamba_state_scatter_with_mask(
    dst: torch.Tensor,
    src: torch.Tensor,
    dst_indices_raw: torch.Tensor,
    step_indices_raw: torch.Tensor,
) -> None:
    """Scatter selected speculative Mamba states into ``dst`` in place."""
    from boltops.generic.triton.mamba_state_scatter import (
        fused_mamba_state_scatter_with_mask as impl,
    )

    return impl(dst, src, dst_indices_raw, step_indices_raw)


def swiglu_fwd(
    x: torch.Tensor,
    weights: torch.Tensor | None = None,
    clamp: float | None = None,
) -> torch.Tensor:
    """Apply bias-free SwiGLU to ``[..., 2F]``, optionally scaling each row."""
    from boltops.generic.triton.swiglu import swiglu_fwd as impl

    return impl(x, weights, clamp)


def swiglu_bwd(
    grad: torch.Tensor,
    x: torch.Tensor,
    out_dtype: torch.dtype | None = None,
    weights: torch.Tensor | None = None,
    clamp: float | None = None,
    *,
    clamp_includes_boundaries: bool | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Return ``dx`` or ``(dx, dw)``; clamp boundaries default to PyTorch's rule."""
    from boltops.generic.triton.swiglu import swiglu_bwd as impl

    return impl(
        grad, x, out_dtype, weights, clamp,
        clamp_includes_boundaries=clamp_includes_boundaries,
    )


_CAUSAL_CONV1D_EXPORTS = frozenset(
    {
        "causal_conv1d_fn",
        "causal_conv1d_update",
    }
)


def __getattr__(name: str):
    """Lazily re-export the causal_conv1d entry points.

    ``boltops.generic.triton.causal_conv1d`` already exposes these names with
    their real signatures; this keeps ``boltops.generic`` importable without
    Triton while avoiding duplicated wrapper signatures in this module.
    """
    if name in _CAUSAL_CONV1D_EXPORTS:
        import importlib

        mod = importlib.import_module("boltops.generic.triton.causal_conv1d")
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "accumulate_embedding_wgrad",
    "attn_res",
    "can_accumulate_embedding_wgrad",
    "causal_conv1d_fn",
    "causal_conv1d_update",
    "fused_indices_to_multihot",
    "fused_mamba_state_scatter_with_mask",
    "fused_mla_rope_inplace",
    "hc_combine_and_mix",
    "hc_combine_norm",
    "hc_mix",
    "indices_to_multihot_bwd",
    "indices_to_multihot_fwd",
    "mla_rope_bwd_inplace",
    "mla_rope_fwd_inplace",
    "swiglu_bwd",
    "swiglu_fwd",
]
