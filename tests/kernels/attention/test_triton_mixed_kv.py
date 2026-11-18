# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Actual compact cache writes and attention for asymmetric INT8/BF16 KV."""

import math

import pytest
import torch

from vllm.v1.attention.backends.triton_attn import (
    TritonAttentionBackend,
    TritonAttentionImpl,
)
from vllm.v1.attention.ops.triton_mixed_kv import mixed_kv_cache_views
from vllm.v1.attention.ops.triton_reshape_and_cache_flash import (
    triton_reshape_and_cache_flash_per_token_head_quant,
)
from vllm.v1.attention.ops.triton_unified_attention import unified_attention
from vllm.v1.kv_cache_interface import FullAttentionSpec, KVQuantMode

MODES = (
    KVQuantMode.INT8_K_BF16_V_PER_TOKEN_HEAD,
    KVQuantMode.BF16_K_INT8_V_PER_TOKEN_HEAD,
)
ALL_MODES = (*MODES, KVQuantMode.INT8_PER_TOKEN_HEAD)


def allocate_cache(mode, *, device, layout="NHD", padded=False, offset=False, slots=16):
    blocks, heads, dim = 9, 2, 256
    if mode == KVQuantMode.INT8_PER_TOKEN_HEAD:
        per_head = dim + 4
        half = slots * heads * per_head
        page_stride = 2 * half + (64 if padded else 0)
        byte_offset = 32 if offset else 0
        raw = torch.full(
            (byte_offset + blocks * page_stride,), 53, dtype=torch.int8, device=device
        )
        inner = (
            (heads * per_head, per_head)
            if layout == "NHD"
            else (per_head, slots * per_head)
        )
        cache = torch.as_strided(
            raw,
            (blocks, 2, slots, heads, per_head),
            (page_stride, half, *inner, 1),
            storage_offset=byte_offset,
        )
        impl = TritonAttentionImpl.__new__(TritonAttentionImpl)
        impl._ensure_scale_caches(cache)
        key, value = cache.unbind(1)
        return cache, (
            key[..., :dim],
            value[..., :dim],
            impl._k_scale_cache,
            impl._v_scale_cache,
        )
    per_head = 3 * dim + 4
    page_bytes = slots * heads * per_head
    page_stride = page_bytes + (64 if padded else 0)
    byte_offset = 32 if offset else 0
    raw = torch.full(
        (byte_offset + blocks * page_stride,), 53, dtype=torch.uint8, device=device
    )
    inner = (
        (heads * per_head, per_head)
        if layout == "NHD"
        else (per_head, slots * per_head)
    )
    cache = torch.as_strided(
        raw,
        (blocks, 1, slots, heads, per_head),
        (page_stride, page_bytes, *inner, 1),
        storage_offset=byte_offset,
    )
    return cache, mixed_kv_cache_views(
        cache, dim, mode == KVQuantMode.INT8_K_BF16_V_PER_TOKEN_HEAD
    )


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("layout", ["NHD", "HND"])
@pytest.mark.parametrize("padded,offset", [(False, False), (True, True)])
def test_compact_views_cover_exact_bytes_and_preserve_strides(
    mode, layout, padded, offset
):
    cache, (k, v, ks, vs) = allocate_cache(
        mode, device="cpu", layout=layout, padded=padded, offset=offset
    )
    quant_k = mode == KVQuantMode.INT8_K_BF16_V_PER_TOKEN_HEAD
    assert k.dtype == (torch.int8 if quant_k else torch.bfloat16)
    assert v.dtype == (torch.bfloat16 if quant_k else torch.int8)
    assert (ks is None) != (vs is None)
    scale = ks if ks is not None else vs
    assert scale.dtype == torch.float32 and scale.shape == (9, 16, 2)
    k.fill_(7)
    v.fill_(11)
    scale.fill_(0.25)
    assert torch.all(k == 7) and torch.all(v == 11) and torch.all(scale == 0.25)
    expected_bytes = 9 * 16 * 2 * (3 * 256 + 4)
    assert cache.numel() == expected_bytes
    assert k.untyped_storage().data_ptr() == cache.untyped_storage().data_ptr()
    assert v.untyped_storage().data_ptr() == cache.untyped_storage().data_ptr()


@pytest.mark.parametrize("mode", MODES)
def test_cache_spec_budgets_exact_native_payload_and_one_scale(mode):
    spec = FullAttentionSpec(
        block_size=16,
        num_kv_heads=4,
        head_size=256,
        dtype=torch.uint8,
        kv_quant_mode=mode,
    )
    shape = TritonAttentionBackend.get_kv_cache_shape(
        3, 16, 4, 256, cache_dtype_str=mode.cache_dtype_str
    )
    assert spec.page_size_bytes == 16 * 4 * (3 * 256 + 4)
    assert math.prod(shape) == 3 * spec.page_size_bytes
    assert spec.page_size_bytes < 16 * 4 * 2 * 256 * 2


def quantized_reference(value):
    scale = (value.float().abs().amax(-1) / 127).clamp(min=1e-6)
    codes = (value.float() / scale[..., None]).clamp(-128, 127).to(torch.int8)
    return codes, scale


@pytest.mark.parametrize("layout", ["NHD", "HND"])
def test_both_int8_scale_views_respect_padding_and_storage_offset(layout):
    cache, (key, value, ks, vs) = allocate_cache(
        KVQuantMode.INT8_PER_TOKEN_HEAD,
        device="cpu",
        layout=layout,
        padded=True,
        offset=True,
    )
    key.fill_(7)
    value.fill_(11)
    ks.fill_(0.125)
    vs.fill_(0.25)
    assert torch.all(key == 7) and torch.all(value == 11)
    assert torch.all(ks == 0.125) and torch.all(vs == 0.25)
    assert ks.stride(0) == cache.stride(0) // 4
    assert ks.stride(1) == cache.stride(2) // 4
    assert ks.stride(2) == cache.stride(3) // 4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("mode", ALL_MODES)
@pytest.mark.parametrize("layout", ["NHD", "HND"])
def test_gpu_cache_write_preserves_bf16_branch_and_paging(mode, layout):
    torch.manual_seed(9)
    cache, (k, v, ks, vs) = allocate_cache(
        mode, device="cuda", layout=layout, padded=True, offset=True
    )
    key = torch.randn(18, 2, 256, device="cuda", dtype=torch.bfloat16)
    value = torch.randn_like(key)
    key[1].zero_()
    value[1].zero_()
    slots = torch.tensor(
        [0, 17, 33, 8, 19, 42, 63, 75, 89, 91, 104, 118, 122, 130, 133, 139, 140, -1],
        device="cuda",
    )
    before = cache.clone()
    triton_reshape_and_cache_flash_per_token_head_quant(key, value, k, v, ks, vs, slots)
    torch.accelerator.synchronize()
    for index, slot in enumerate(slots.cpu().tolist()):
        if slot < 0:
            continue
        block, pos = divmod(slot, 16)
        for source, stored, scale_cache in ((key, k, ks), (value, v, vs)):
            if scale_cache is None:
                assert torch.equal(stored[block, pos], source[index])
            else:
                codes, scales = quantized_reference(source)
                torch.testing.assert_close(scale_cache[block, pos], scales[index])
                # Reciprocal multiplication can differ from division at a
                # truncation boundary, by at most one quantized code.
                assert (stored[block, pos].int() - codes[index].int()).abs().max() <= 1
    assert torch.equal(cache[8, :, 15], before[8, :, 15])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("mode", ALL_MODES)
@pytest.mark.parametrize("query_len", [1, 8])
@pytest.mark.parametrize("layout", ["NHD", "HND"])
@pytest.mark.parametrize("block_size", [16, 528, 704, 768, 1056, 1536])
def test_gpu_attention_matches_actual_dequantized_cache(
    mode, query_len, layout, block_size
):
    torch.manual_seed(19)
    _, (k, v, ks, vs) = allocate_cache(
        mode, device="cuda", layout=layout, padded=True, offset=True, slots=block_size
    )
    length, kv_heads, q_heads, dim = block_size + 13, 2, 4, 256
    key = torch.randn(length, kv_heads, dim, device="cuda", dtype=torch.bfloat16)
    value = torch.randn_like(key)
    blocks = torch.tensor(
        [[3, 1, 8, 0, 7, 2, 6, 4, 5]], dtype=torch.int32, device="cuda"
    )
    time = torch.arange(length, device="cuda")
    slots = blocks[0, time // block_size].long() * block_size + time % block_size
    triton_reshape_and_cache_flash_per_token_head_quant(key, value, k, v, ks, vs, slots)
    query = torch.randn(query_len, q_heads, dim, device="cuda", dtype=torch.bfloat16)
    output = torch.empty_like(query)
    query_starts = torch.tensor([0, query_len], dtype=torch.int32, device="cuda")
    seq_lens = torch.tensor([length], dtype=torch.int32, device="cuda")
    segments = 16
    unified_attention(
        q=query,
        k=k,
        v=v,
        out=output,
        cu_seqlens_q=query_starts,
        max_seqlen_q=query_len,
        seqused_k=seq_lens,
        max_seqlen_k=length,
        softmax_scale=dim**-0.5,
        causal=True,
        window_size=(-1, -1),
        block_table=blocks,
        softcap=0,
        q_descale=None,
        k_descale=None,
        v_descale=None,
        kv_quant_mode=mode,
        k_scale_cache=ks,
        v_scale_cache=vs,
        seq_threshold_3D=128,
        num_par_softmax_segments=segments,
        softmax_segm_output=torch.empty((1, q_heads, segments, dim), device="cuda"),
        softmax_segm_max=torch.empty((1, q_heads, segments), device="cuda"),
        softmax_segm_expsum=torch.empty((1, q_heads, segments), device="cuda"),
    )
    block_idx, slot_idx = slots // block_size, slots % block_size
    actual_k, actual_v = k[block_idx, slot_idx].float(), v[block_idx, slot_idx].float()
    if ks is not None:
        actual_k *= ks[block_idx, slot_idx, :, None]
    if vs is not None:
        actual_v *= vs[block_idx, slot_idx, :, None]
    actual_k = actual_k.repeat_interleave(q_heads // kv_heads, dim=1)
    actual_v = actual_v.repeat_interleave(q_heads // kv_heads, dim=1)
    scores = torch.einsum("qhd,khd->hqk", query.float(), actual_k) * dim**-0.5
    mask = torch.arange(length, device="cuda")[None, :] <= (
        length - query_len + torch.arange(query_len, device="cuda")[:, None]
    )
    scores.masked_fill_(~mask[None], -torch.inf)
    expected = torch.einsum("hqk,khd->qhd", scores.softmax(-1), actual_v)
    torch.testing.assert_close(output.float(), expected, atol=0.012, rtol=0.025)
