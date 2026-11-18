# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unused optional FlashAttention binaries must not block other backends."""

import importlib.util
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from vllm.platforms import current_platform
from vllm.v1.attention.backends import fa_utils

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda(), reason="Tests cover the optional CUDA FA extension"
)


def test_cuda_fa_utils_does_not_import_flash_attention_eagerly(monkeypatch):
    attempts = []

    def fail_import(name):
        attempts.append(name)
        raise ImportError("test FlashAttention is unavailable")

    monkeypatch.setattr("importlib.import_module", fail_import)
    spec = importlib.util.spec_from_file_location(
        "fa_lazy_import_test", fa_utils.__file__
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert attempts == []
    assert callable(module.flash_attn_varlen_func)
    assert callable(module.get_scheduler_metadata)


def test_explicit_flash_attention_request_reports_missing_extension(monkeypatch):
    fa_utils._get_cuda_flash_attn_callable.cache_clear()

    def fail_import(name):
        raise ImportError("missing test CUDA binary")

    monkeypatch.setattr(fa_utils, "import_module", fail_import)
    try:
        assert not fa_utils.is_flash_attn_varlen_func_available()
        for function in (
            fa_utils.flash_attn_varlen_func,
            fa_utils.get_scheduler_metadata,
        ):
            with pytest.raises(
                ImportError, match="CUDA FlashAttention backend is unavailable"
            ) as error:
                function()
            assert isinstance(error.value.__cause__, ImportError)
            assert "missing test CUDA binary" in str(error.value.__cause__)
    finally:
        fa_utils._get_cuda_flash_attn_callable.cache_clear()


def test_available_flash_attention_forwards_arguments_and_caches_import(monkeypatch):
    fa_utils._get_cuda_flash_attn_callable.cache_clear()
    calls = []
    implementation = SimpleNamespace(
        flash_attn_varlen_func=lambda *args, **kw: (args, kw),
        get_scheduler_metadata=lambda *args, **kw: ("metadata", args, kw),
    )

    def import_implementation(name):
        calls.append(name)
        return implementation

    monkeypatch.setattr(fa_utils, "import_module", import_implementation)
    try:
        assert fa_utils.flash_attn_varlen_func(1, 2, causal=True) == (
            (1, 2),
            {"causal": True},
        )
        assert fa_utils.flash_attn_varlen_func(3) == ((3,), {})
        assert calls == ["vllm.vllm_flash_attn"]
        assert fa_utils.get_scheduler_metadata(4, version=3) == (
            "metadata",
            (4,),
            {"version": 3},
        )
    finally:
        fa_utils._get_cuda_flash_attn_callable.cache_clear()


def test_forced_flash_backend_reports_unavailable_in_selection(monkeypatch):
    from vllm.platforms.interface import DeviceCapability
    from vllm.v1.attention.backends import flash_attn

    monkeypatch.setattr(
        flash_attn, "is_flash_attn_varlen_func_available", lambda: False
    )
    reason = flash_attn.FlashAttentionBackend.supports_combination(
        head_size=256,
        dtype=torch.bfloat16,
        kv_cache_dtype="auto",
        block_size=16,
        use_mla=False,
        has_sink=False,
        use_sparse=False,
        device_capability=DeviceCapability(8, 0),
    )
    assert "FlashAttention extensions are unavailable" in reason
    assert "TRITON_ATTN" in reason


def test_available_flash_backend_keeps_supported_combination(monkeypatch):
    from vllm.platforms.interface import DeviceCapability
    from vllm.v1.attention.backends import flash_attn

    monkeypatch.setattr(flash_attn, "is_flash_attn_varlen_func_available", lambda: True)
    assert (
        flash_attn.FlashAttentionBackend.supports_combination(
            head_size=256,
            dtype=torch.bfloat16,
            kv_cache_dtype="auto",
            block_size=16,
            use_mla=False,
            has_sink=False,
            use_sparse=False,
            device_capability=DeviceCapability(8, 0),
        )
        is None
    )


def test_qwen_model_inspection_and_other_backends_work_without_flash_attention():
    code = """
import importlib.abc
import sys
class BlockFlashAttention(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith('vllm.vllm_flash_attn'):
            raise ImportError('FlashAttention intentionally unavailable for test')
sys.meta_path.insert(0, BlockFlashAttention())
from vllm.model_executor.models.qwen3_5 import Qwen3_5ForConditionalGeneration
from vllm.model_executor.layers.attention.mm_encoder_attention import MMEncoderAttention
from vllm.v1.attention.backends.triton_attn import TritonAttentionBackend
from vllm.v1.attention.backends.fa_utils import (
    get_flash_attn_version,
    is_flash_attn_varlen_func_available,
    flash_attn_varlen_func,
)
assert Qwen3_5ForConditionalGeneration is not None
assert MMEncoderAttention is not None
assert TritonAttentionBackend.get_name() == 'TRITON_ATTN'
assert get_flash_attn_version() is None
assert not is_flash_attn_varlen_func_available()
try:
    flash_attn_varlen_func()
except ImportError as error:
    assert 'CUDA FlashAttention backend is unavailable' in str(error)
else:
    raise AssertionError('Explicit FlashAttention request unexpectedly succeeded')
print('Qwen model inspection without optional FlashAttention: PASS')
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=Path(__file__).resolve().parents[3],
        text=True,
        capture_output=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "model inspection without optional FlashAttention: PASS" in result.stdout


def test_pure_rotary_subpackage_imports_without_attention_extension(monkeypatch):
    import vllm.vllm_flash_attn as package

    monkeypatch.setattr(package, "is_fa_version_supported", lambda version: False)
    from vllm.vllm_flash_attn.layers.rotary import apply_rotary_emb

    assert callable(apply_rotary_emb)
    with pytest.raises(ImportError, match="CUDA FlashAttention is unavailable"):
        _ = package.flash_attn_varlen_func


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("neox", [True, False])
@pytest.mark.parametrize("fp32", [True, False])
def test_real_vision_rotary_cuda_matches_fp32_gold_without_flash_attention(neox, fp32):
    from vllm.model_executor.layers.rotary_embedding.common import ApplyRotaryEmb

    torch.manual_seed(19)
    x = torch.randn(17, 4, 64, device="cuda", dtype=torch.bfloat16)
    phase = torch.randn(17, 32, device="cuda", dtype=torch.float32)
    cos, sin = phase.cos(), phase.sin()
    if not fp32:
        cos, sin = cos.to(x.dtype), sin.to(x.dtype)
    # Construct only the standard module attributes; call the production CUDA
    # method directly, independently of global custom-op enable/disable flags.
    op = ApplyRotaryEmb.__new__(ApplyRotaryEmb)
    torch.nn.Module.__init__(op)
    op.is_neox_style = neox
    op.enable_fp32_compute = fp32
    actual = op.forward_cuda(x, cos, sin)
    gold = ApplyRotaryEmb.forward_static(x, cos, sin, neox, True)
    assert actual.shape == x.shape and actual.dtype == x.dtype
    torch.testing.assert_close(actual.float(), gold.float(), atol=0.03125, rtol=0.008)
