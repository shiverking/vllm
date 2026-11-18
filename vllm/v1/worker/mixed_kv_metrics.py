# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Read-only measurements of allocated and active mixed KV cache pages."""

from math import prod

import torch

from vllm.v1.kv_cache_interface import AttentionSpec, MambaSpec, UniformTypeKVCacheSpecs


def _tensors(value):
    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from _tensors(item)


def _payload_bytes(spec):
    if isinstance(spec, MambaSpec):
        return sum(
            prod(s) * torch.empty((), dtype=d).element_size()
            for s, d in zip(spec.shapes, spec.dtypes)
        )
    if isinstance(spec, AttentionSpec):
        scales = 0
        if spec.kv_quant_mode.is_per_token_head:
            scales = (
                (1 if spec.kv_quant_mode.is_asymmetric else 2)
                * spec.block_size
                * spec.num_kv_heads
                * 4
            )
        return spec.real_page_size_bytes + scales
    return spec.page_size_bytes


def get_mixed_kv_cache_metrics(runner):
    """Describe real tensor storage and block-table occupancy, without syncing CUDA.

    Active bytes count physical cache pages for currently scheduled requests.
    Cached prefixes that are idle are not represented in runner block tables;
    the scheduler's cache-usage metric remains authoritative for the whole pool.
    """
    config = runner.kv_cache_config
    storages = {}
    for tensor in _tensors(runner.kv_caches):
        storage = tensor.untyped_storage()
        storages[(str(tensor.device), storage.data_ptr())] = storage.nbytes()
    reserved = sum(storages.values())
    planned = sum(t.size for t in config.kv_cache_tensors)
    num_reqs = runner.input_batch.num_reqs
    all_active_blocks = set()
    groups = []
    for index, group in enumerate(config.kv_cache_groups):
        spec = group.kv_cache_spec
        specs = (
            spec.kv_cache_specs
            if isinstance(spec, UniformTypeKVCacheSpecs)
            else {name: spec for name in group.layer_names}
        )
        table = runner.input_batch.block_table[index]
        blocks: set[int] = set()
        for row in range(num_reqs):
            count = int(table.num_blocks_per_row[row])
            blocks.update(
                int(x) // table.blocks_per_kv_block
                for x in table.block_table.np[row, :count]
                if int(x) != 0
            )
        blocks.discard(0)
        all_active_blocks.update(blocks)
        layer_rows = []
        for name, layer in specs.items():
            item = {
                "name": name,
                "type": type(layer).__name__,
                "block_size": layer.block_size,
                "page_size_bytes": layer.page_size_bytes,
                "payload_page_bytes": _payload_bytes(layer),
            }
            if isinstance(layer, AttentionSpec):
                item.update(
                    dtype=str(layer.dtype),
                    cache_dtype=layer.kv_quant_mode.cache_dtype_str,
                    num_kv_heads=layer.num_kv_heads,
                    head_size=layer.head_size,
                )
            if isinstance(layer, MambaSpec):
                item.update(
                    dtypes=[str(d) for d in layer.dtypes],
                    shapes=[list(s) for s in layer.shapes],
                )
            layer_rows.append(item)
        groups.append(
            {
                "group_id": index,
                "active_manager_blocks": len(blocks),
                "layers": layer_rows,
                "active_page_payload_bytes": len(blocks)
                * sum(r["payload_page_bytes"] for r in layer_rows),
            }
        )
    bytes_per_block = planned // config.num_blocks
    active_bytes = len(all_active_blocks) * bytes_per_block
    payload = sum(g["active_page_payload_bytes"] for g in groups)
    return {
        "mode": runner.cache_config.kv_cache_mixed_mode or "off",
        "num_blocks": config.num_blocks,
        "reserved_pool_bytes": reserved,
        "planned_pool_bytes": planned,
        "unique_tensor_storages": len(storages),
        "pool_bytes_per_block": bytes_per_block,
        "active_requests": num_reqs,
        "active_manager_blocks": len(all_active_blocks),
        "active_physical_page_bytes": active_bytes,
        "active_page_payload_bytes": payload,
        "active_page_padding_and_unused_layer_bytes": active_bytes - payload,
        "active_scope": "scheduled requests; idle prefix-cache pages excluded",
        "groups": groups,
    }
