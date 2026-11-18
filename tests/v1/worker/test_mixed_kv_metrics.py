# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm.v1.core.fixed_prefix import FixedPrefixRegistry
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    KVCacheTensor,
    KVQuantMode,
    MambaSpec,
)
from vllm.v1.worker.fixed_prefix_utils import copy_fixed_prefix_pages
from vllm.v1.worker.mixed_kv_metrics import get_mixed_kv_cache_metrics


def test_real_storage_dedup_and_live_page_padding():
    fa = FullAttentionSpec(
        block_size=16, num_kv_heads=1, head_size=32, dtype=torch.bfloat16
    )
    mamba = MambaSpec(
        block_size=128, shapes=((2, 2),), dtypes=(torch.float32,), page_size_padded=2048
    )
    groups = [KVCacheGroupSpec(["fa"], fa), KVCacheGroupSpec(["state"], mamba)]
    pool = torch.zeros(4 * 2048, dtype=torch.uint8)
    tables = [
        SimpleNamespace(
            num_blocks_per_row=[2, 0],
            blocks_per_kv_block=1,
            block_table=SimpleNamespace(np=np.array([[1, 2], [0, 0]])),
        ),
        SimpleNamespace(
            num_blocks_per_row=[1, 0],
            blocks_per_kv_block=1,
            block_table=SimpleNamespace(np=np.array([[3], [0]])),
        ),
    ]
    runner = SimpleNamespace(
        kv_cache_config=KVCacheConfig(
            4, [KVCacheTensor(pool.numel(), ["fa", "state"])], groups
        ),
        kv_caches=[pool.view(4, 2048), [pool.view(4, 2048)]],
        input_batch=SimpleNamespace(num_reqs=2, block_table=tables),
        cache_config=SimpleNamespace(kv_cache_mixed_mode="balanced"),
    )
    result = get_mixed_kv_cache_metrics(runner)
    assert result["unique_tensor_storages"] == 1
    assert result["reserved_pool_bytes"] == result["planned_pool_bytes"] == 8192
    assert result["active_physical_page_bytes"] == 6144
    assert result["active_page_payload_bytes"] == 2 * 2048 + 16
    assert result["active_page_padding_and_unused_layer_bytes"] == 2032


def test_kernel_subpages_resolve_to_manager_block_ids():
    spec = FullAttentionSpec(
        block_size=16, num_kv_heads=1, head_size=32, dtype=torch.bfloat16
    )
    pool = torch.zeros(4 * 2048, dtype=torch.uint8)
    runner = SimpleNamespace(
        kv_cache_config=KVCacheConfig(
            4, [KVCacheTensor(pool.numel(), ["fa"])], [KVCacheGroupSpec(["fa"], spec)]
        ),
        kv_caches=[pool],
        cache_config=SimpleNamespace(kv_cache_mixed_mode="off"),
        input_batch=SimpleNamespace(
            num_reqs=1,
            block_table=[
                SimpleNamespace(
                    num_blocks_per_row=[4],
                    blocks_per_kv_block=2,
                    block_table=SimpleNamespace(np=np.array([[2, 3, 4, 5]])),
                )
            ],
        ),
    )
    result = get_mixed_kv_cache_metrics(runner)
    assert result["active_manager_blocks"] == 2
    assert result["active_physical_page_bytes"] == 4096


def test_fixed_prefix_copies_whole_shared_raw_page():
    page = 64
    pool = torch.arange(page * 4, dtype=torch.int64).to(torch.uint8)
    source = pool[page : 2 * page].clone()
    spec = MambaSpec(
        block_size=16,
        shapes=((4,), (4,)),
        dtypes=(torch.bfloat16, torch.float32),
        page_size_padded=page,
    )
    # Both state views have offsets into the same physical pages.
    conv = pool[:8].view(torch.bfloat16)
    state = pool[8:24].view(torch.float32)
    groups = [KVCacheGroupSpec(["state"], spec)]
    context = {"state": SimpleNamespace(kv_cache=[conv, state])}
    copy_fixed_prefix_pages([(0, 1, 3)], groups, context)
    assert torch.equal(pool[3 * page : 4 * page], source)
    assert torch.equal(pool[page : 2 * page], source)
    with pytest.raises(ValueError, match="exceeds"):
        copy_fixed_prefix_pages([(0, 1, 4)], groups, context)


def test_prefix_reservation_uses_each_group_block_size():
    fa = FullAttentionSpec(
        block_size=768, num_kv_heads=4, head_size=256, dtype=torch.bfloat16
    )
    quant = FullAttentionSpec(
        block_size=1536,
        num_kv_heads=4,
        head_size=256,
        dtype=torch.int8,
        kv_quant_mode=KVQuantMode.INT8_PER_TOKEN_HEAD,
    )
    state = MambaSpec(
        block_size=1024,
        shapes=((1,),),
        dtypes=(torch.float32,),
        mamba_cache_mode="align",
    )
    managers = [
        SimpleNamespace(block_size=s.block_size, kv_cache_spec=s)
        for s in (fa, quant, state)
    ]
    manager = SimpleNamespace(
        max_model_len=8192,
        block_pool=SimpleNamespace(num_gpu_blocks=10000),
        coordinator=SimpleNamespace(single_type_managers=managers),
    )
    registry = FixedPrefixRegistry(manager)
    status = registry.prepare("example", list(range(1000)), "salt")
    assert status["reserved_blocks"] == 4
    assert registry.entries["example"]["block_sizes"] == [768, 1536, 1024]
