# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from vllm.config.mixed_kv import FULL_ATTENTION_LAYERS, get_mixed_kv_layer_dtype
from vllm.v1.core.kv_cache_coordinator import get_kv_cache_coordinator
from vllm.v1.core.kv_cache_utils import (
    _get_mixed_kv_cache_groups,
    get_kv_cache_groups,
    resolve_kv_cache_block_sizes,
)
from vllm.v1.core.single_type_kv_cache_manager import MambaManager
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVQuantMode,
    MambaSpec,
    get_kv_quant_mode,
)


def config(mode="balanced", mamba_mode="none", **cache_updates):
    cache = SimpleNamespace(
        **(
            dict(
                kv_cache_mixed_mode=mode,
                block_size=1024,
                user_specified_block_size=False,
                enable_prefix_caching=mamba_mode != "none",
                hash_block_size=None,
            )
            | cache_updates
        )
    )
    return SimpleNamespace(
        cache_config=cache,
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=1, prefill_context_parallel_size=1
        ),
        kv_transfer_config=None,
    )


def specs(mode="balanced", mamba_mode="none", mamba_block_size=None):
    mamba_block_size = mamba_block_size or (8192 if mamba_mode == "none" else 1024)
    result = {}
    for layer in range(32):
        if layer in FULL_ATTENTION_LAYERS:
            quant_mode = get_kv_quant_mode(get_mixed_kv_layer_dtype(mode, layer))
            dtype = (
                torch.bfloat16
                if quant_mode == KVQuantMode.NONE
                else torch.uint8
                if quant_mode.is_asymmetric
                else torch.int8
            )
            result[f"layer.{layer}"] = FullAttentionSpec(
                block_size=1024,
                num_kv_heads=4,
                head_size=256,
                dtype=dtype,
                kv_quant_mode=quant_mode,
            )
        else:
            result[f"layer.{layer}"] = MambaSpec(
                block_size=mamba_block_size,
                shapes=((8192, 3), (32, 128, 128)),
                dtypes=(torch.bfloat16, torch.float32),
                page_size_padded=4 * 1024 * 1024,
                mamba_cache_mode=mamba_mode,
            )
    return result


@pytest.mark.parametrize("mode", ["gentle", "balanced", "aggressive"])
def test_profile_pages_are_uniform_compact_and_have_no_padding_layers(mode):
    groups = get_kv_cache_groups(config(mode), specs(mode))
    assert len(groups) == 32
    assert all(len(group.layer_names) == 1 for group in groups)
    assert len({name for group in groups for name in group.layer_names}) == 32
    assert {group.kv_cache_spec.page_size_bytes for group in groups} == {2196480}
    for group in groups:
        spec = group.kv_cache_spec
        if isinstance(spec, FullAttentionSpec):
            expected = (
                528
                if spec.kv_quant_mode == KVQuantMode.NONE
                else 704
                if spec.kv_quant_mode.is_asymmetric
                else 1056
            )
            assert spec.block_size == expected
            raw = replace(spec, page_size_padded=None).page_size_bytes
            assert raw <= spec.page_size_bytes <= raw * 1.02
        else:
            assert isinstance(spec, MambaSpec)
            assert spec.block_size == 8192
            assert spec.dtypes == (torch.bfloat16, torch.float32)


def test_int8_precision_increases_tokens_per_page_instead_of_only_padding():
    costs = []
    for mode in ("gentle", "balanced", "aggressive"):
        groups = get_kv_cache_groups(config(mode), specs(mode))
        costs.append(
            sum(
                group.kv_cache_spec.page_size_bytes / group.kv_cache_spec.block_size
                for group in groups
                if isinstance(group.kv_cache_spec, FullAttentionSpec)
            )
        )
    assert costs == [30160, 29120, 27040]
    assert 8 * 4096 > costs[0] > costs[1] > costs[2]


def test_off_mode_preserves_upstream_grouping():
    cache_specs = specs("off")
    assert _get_mixed_kv_cache_groups(config("off"), cache_specs) is None
    groups = get_kv_cache_groups(config("off"), cache_specs)
    assert len(groups) == 4
    assert all(len(group.layer_names) == 8 for group in groups)
    assert all(group.kv_cache_spec.block_size in (1024, 8192) for group in groups)


@pytest.mark.parametrize("block_size", [528, 768, 1536])
def test_compatible_explicit_block_size_is_preserved(block_size):
    groups = get_kv_cache_groups(
        config(block_size=block_size, user_specified_block_size=True), specs()
    )
    assert {
        group.kv_cache_spec.block_size
        for group in groups
        if isinstance(group.kv_cache_spec, FullAttentionSpec)
        and group.kv_cache_spec.kv_quant_mode == KVQuantMode.NONE
    } == {block_size}


def test_incompatible_explicit_block_size_reports_required_alignment():
    with pytest.raises(ValueError, match="at least 528"):
        get_kv_cache_groups(
            config(block_size=1024, user_specified_block_size=True), specs()
        )


@pytest.mark.parametrize("mamba_mode", ["all", "align"])
def test_prefix_state_cadence_is_preserved_and_alignment_is_bounded(mamba_mode):
    cfg = config(mamba_mode=mamba_mode)
    groups = get_kv_cache_groups(cfg, specs(mamba_mode=mamba_mode))
    assert {
        group.kv_cache_spec.block_size
        for group in groups
        if isinstance(group.kv_cache_spec, MambaSpec)
    } == {1024}
    assert {group.kv_cache_spec.page_size_bytes for group in groups} == {3194880}
    assert {
        group.kv_cache_spec.block_size
        for group in groups
        if isinstance(group.kv_cache_spec, FullAttentionSpec)
    } == {768, 1024, 1536}
    kv_config = KVCacheConfig(
        num_blocks=128, kv_cache_tensors=[], kv_cache_groups=groups
    )
    assert resolve_kv_cache_block_sizes(kv_config, cfg) == (3072, 256)


def test_none_state_sentinel_does_not_inflate_scheduler_alignment_or_allocations():
    cfg = config()
    groups = get_kv_cache_groups(cfg, specs())
    kv_config = KVCacheConfig(
        num_blocks=128, kv_cache_tensors=[], kv_cache_groups=groups
    )
    scheduler_size, hash_size = resolve_kv_cache_block_sizes(kv_config, cfg)
    assert (scheduler_size, hash_size) == (2112, 2112)
    coordinator = get_kv_cache_coordinator(
        kv_cache_config=kv_config,
        max_model_len=8192,
        max_num_batched_tokens=8192,
        use_eagle=False,
        enable_caching=False,
        enable_kv_cache_events=False,
        dcp_world_size=1,
        pcp_world_size=1,
        scheduler_block_size=scheduler_size,
        hash_block_size=hash_size,
    )
    mamba_managers = [
        manager
        for manager in coordinator.single_type_managers
        if isinstance(manager, MambaManager)
    ]
    assert len(mamba_managers) == 24
    for manager in mamba_managers:
        assert manager.block_size == 8192
        assert manager.get_num_blocks_to_allocate("request", 8000, [], 0, 8000) == 1


@pytest.mark.parametrize(
    "state_block, expected_base", [(528, 528), (768, 576), (1024, 768), (2048, 1536)]
)
def test_general_prefix_state_cadence_derives_smallest_compatible_page(
    state_block, expected_base
):
    cfg = config(mamba_mode="align", block_size=state_block)
    groups = get_kv_cache_groups(
        cfg, specs(mamba_mode="align", mamba_block_size=state_block)
    )
    assert {
        group.kv_cache_spec.block_size
        for group in groups
        if isinstance(group.kv_cache_spec, FullAttentionSpec)
        and group.kv_cache_spec.kv_quant_mode == KVQuantMode.NONE
    } == {expected_base}
    assert {
        group.kv_cache_spec.block_size
        for group in groups
        if isinstance(group.kv_cache_spec, MambaSpec)
    } == {state_block}


def test_incompatible_explicit_prefix_attention_block_is_rejected():
    with pytest.raises(ValueError, match="multiple of 6000"):
        get_kv_cache_groups(
            config(mamba_mode="all", block_size=768, user_specified_block_size=True),
            specs(mamba_mode="all", mamba_block_size=2000),
        )
