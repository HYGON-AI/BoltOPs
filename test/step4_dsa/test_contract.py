# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT
"""CPU-safe contract tests for the Step-4 DSA public facade."""

from __future__ import annotations

from boltops.step4_dsa import (
    CORE_DSA_CAPABILITY,
    LOGICAL_PREFILL_IDS_CAPABILITY,
    STEP4_DSA_CAPABILITIES,
    STEP4_DSA_OPS_API_VERSION,
    TILED_PREFILL_CAPABILITY,
    triton_build_rope_cache,
    triton_csa_compress_regions,
    triton_csa_prefill,
    triton_csa_region_layout,
    triton_decode_sparse_meta,
    triton_indexer_logits,
    triton_indexer_norm_rope,
    triton_merge_split_states,
    triton_prefill_sparse_meta,
    triton_region_topk_ids,
    triton_sparse_attention_decode,
    triton_sparse_attention_prefill,
    triton_topk_select_and_pack,
)

CORE_SYMBOLS = (
    "triton_build_rope_cache",
    "triton_indexer_norm_rope",
    "triton_csa_region_layout",
    "triton_csa_compress_regions",
    "triton_indexer_logits",
    "triton_region_topk_ids",
    "triton_topk_select_and_pack",
    "triton_prefill_sparse_meta",
    "triton_decode_sparse_meta",
    "triton_sparse_attention_prefill",
    "triton_sparse_attention_decode",
    "triton_merge_split_states",
)


def test_vendor_contract_constants():
    assert STEP4_DSA_OPS_API_VERSION == "step4-dsa-ops-v1"
    assert CORE_DSA_CAPABILITY in STEP4_DSA_CAPABILITIES
    assert LOGICAL_PREFILL_IDS_CAPABILITY in STEP4_DSA_CAPABILITIES
    assert TILED_PREFILL_CAPABILITY in STEP4_DSA_CAPABILITIES


def test_core_symbols_are_callable():
    namespace = {
        "triton_build_rope_cache": triton_build_rope_cache,
        "triton_indexer_norm_rope": triton_indexer_norm_rope,
        "triton_csa_region_layout": triton_csa_region_layout,
        "triton_csa_compress_regions": triton_csa_compress_regions,
        "triton_indexer_logits": triton_indexer_logits,
        "triton_region_topk_ids": triton_region_topk_ids,
        "triton_topk_select_and_pack": triton_topk_select_and_pack,
        "triton_prefill_sparse_meta": triton_prefill_sparse_meta,
        "triton_decode_sparse_meta": triton_decode_sparse_meta,
        "triton_sparse_attention_prefill": triton_sparse_attention_prefill,
        "triton_sparse_attention_decode": triton_sparse_attention_decode,
        "triton_merge_split_states": triton_merge_split_states,
    }
    for name in CORE_SYMBOLS:
        assert callable(namespace[name])
    assert callable(triton_csa_prefill)


def test_config_architecture_uses_device_metadata(monkeypatch):
    from boltops.step4_dsa.triton import common

    monkeypatch.setattr(common.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(common, "get_arch", lambda: "gfx938")
    assert common._device_arch_for_config() == "gfx938"


def test_occupancy_json_loaders_use_architecture():
    from boltops.step4_dsa.triton.decode import _load_decode_device_configs
    from boltops.step4_dsa.triton.prefill import (
        _load_prefill_device_configs,
        _load_prefill_tiled_device_configs,
    )

    for loader in (
        _load_decode_device_configs,
        _load_prefill_device_configs,
        _load_prefill_tiled_device_configs,
    ):
        loader.cache_clear()
        tuned = loader("gfx938")
        missing = loader("gfx936")
        loader.cache_clear()
        assert tuned["metadata"]["arch"] == "gfx938"
        assert tuned["configs"]
        assert missing == {}
