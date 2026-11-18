# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Zero-copy typed views over compact asymmetric INT8/BF16 cache pages."""

import torch


def mixed_kv_cache_views(
    cache: torch.Tensor, head_size: int, quantize_key: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """View packed bytes as K, V and the quantized branch's FP32 scale.

    The semantic cache shape is ``(blocks, 1, slots, heads, 3*D+4)``.
    K8/V16 stores ``[K:int8, K_scale:fp32, V:bf16]`` per head;
    K16/V8 stores ``[K:bf16, V:int8, V_scale:fp32]``. Views respect
    allocator padding, NHD/HND strides and a nonzero storage offset.
    """
    if cache.dtype != torch.uint8 or cache.ndim != 5 or cache.shape[1] != 1:
        raise ValueError("Mixed KV storage must be a uint8 (B,1,T,H,bytes) tensor")
    if head_size % 4 or cache.shape[-1] != 3 * head_size + 4:
        raise ValueError("Mixed KV requires a head size divisible by four")
    blocks, _, slots, heads, _ = cache.shape
    byte_strides = (cache.stride(0), cache.stride(2), cache.stride(3))
    storage = cache.untyped_storage()

    def view(dtype, offset, scale=False):
        item_size = torch.empty((), dtype=dtype).element_size()
        byte_offset = cache.storage_offset() + offset
        if byte_offset % item_size or any(s % item_size for s in byte_strides):
            raise ValueError("Mixed KV cache byte strides are not dtype aligned")
        size = (blocks, slots, heads) if scale else (blocks, slots, heads, head_size)
        stride = tuple(s // item_size for s in byte_strides)
        if not scale:
            stride += (1,)
        return torch.empty(0, dtype=dtype, device=cache.device).set_(
            storage, byte_offset // item_size, size, stride
        )

    if quantize_key:
        return (
            view(torch.int8, 0),
            view(torch.bfloat16, head_size + 4),
            view(torch.float32, head_size, scale=True),
            None,
        )
    return (
        view(torch.bfloat16, 0),
        view(torch.int8, 2 * head_size),
        None,
        view(torch.float32, 3 * head_size, scale=True),
    )
