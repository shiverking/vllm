# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Copy immutable prefix pages into private continuation pages."""

import torch

from vllm.v1.kv_cache_interface import UniformTypeKVCacheSpecs


def _cache_tensors(value):
    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from _cache_tensors(item)


def copy_fixed_prefix_pages(copies, groups, forward_context):
    """Copy entire physical pages, including INT8 scales and recurrent states.

    Group block IDs are manager IDs. Copying raw pages preserves every storage
    layout, including asymmetric K/V and convolution/SSM views in one page.
    """
    copied = set()
    for group_id, source, target in copies:
        if source == target:
            continue
        group = groups[group_id]
        for name in group.layer_names:
            spec = group.kv_cache_spec
            if isinstance(spec, UniformTypeKVCacheSpecs):
                spec = spec.kv_cache_specs[name]
            page_bytes = spec.page_size_bytes
            for tensor in _cache_tensors(forward_context[name].kv_cache):
                storage = tensor.untyped_storage()
                key = (storage.data_ptr(), source, target, page_bytes)
                if key in copied:
                    continue
                if (
                    min(source, target) <= 0
                    or (max(source, target) + 1) * page_bytes > storage.nbytes()
                ):
                    raise ValueError("Fixed prefix copy exceeds allocated cache pages")
                raw = torch.empty(0, dtype=torch.uint8, device=tensor.device).set_(
                    storage
                )
                raw[target * page_bytes : (target + 1) * page_bytes].copy_(
                    raw[source * page_bytes : (source + 1) * page_bytes]
                )
                copied.add(key)
