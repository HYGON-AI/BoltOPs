# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT
"""Triton implementations for the Generic operator family."""

from .attn_res import attn_res
from .causal_conv1d import causal_conv1d_fn, causal_conv1d_update
from .embedding_wgrad import accumulate_embedding_wgrad, can_accumulate_embedding_wgrad
from .hc_combine import hc_combine_and_mix, hc_combine_norm, hc_mix
from .indices_converter import (
    fused_indices_to_multihot,
    indices_to_multihot_bwd,
    indices_to_multihot_fwd,
)
from .mamba_state_scatter import fused_mamba_state_scatter_with_mask
from .mla_rope import fused_mla_rope_inplace, mla_rope_bwd_inplace, mla_rope_fwd_inplace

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
]
