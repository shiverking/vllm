# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest

from vllm.config.mixed_kv import (
    FULL_ATTENTION_LAYERS,
    get_mixed_kv_layer_bits,
    get_mixed_kv_layer_dtype,
    get_mixed_kv_quantized_branches,
    resolve_mixed_kv_mode,
    supports_mixed_kv_profiles,
)


def text_config(**updates):
    values = dict(
        model_type="qwen3_5_text",
        num_hidden_layers=32,
        hidden_size=4096,
        num_attention_heads=16,
        num_key_value_heads=4,
        head_dim=256,
        layer_types=[
            "full_attention" if i in FULL_ATTENTION_LAYERS else "linear_attention"
            for i in range(32)
        ],
    )
    return SimpleNamespace(**(values | updates))


@pytest.mark.parametrize(
    "mode, expected",
    [
        ("gentle", {(27, "K"), (31, "K"), (31, "V")}),
        ("balanced", {(23, "V"), (27, "K"), (31, "K"), (31, "V")}),
        (
            "aggressive",
            {(layer, branch) for layer in (23, 27, 31) for branch in ("K", "V")},
        ),
        ("off", set()),
    ],
)
def test_profiles_have_exact_calibrated_branch_masks(mode, expected):
    assert set(get_mixed_kv_quantized_branches(mode)) == expected
    actual = {
        (layer, branch)
        for layer in range(32)
        for index, branch in enumerate(("K", "V"))
        if get_mixed_kv_layer_bits(mode, layer)[index] == 8
    }
    assert actual == expected


def test_asymmetric_profile_uses_distinct_native_cache_types():
    assert get_mixed_kv_layer_dtype("balanced", 23) == "bf16_k_int8_v_per_token_head"
    assert get_mixed_kv_layer_dtype("balanced", 27) == "int8_k_bf16_v_per_token_head"
    assert get_mixed_kv_layer_dtype("balanced", 31) == "int8_per_token_head"
    assert get_mixed_kv_layer_dtype("balanced", 3) == "bfloat16"


def test_default_is_balanced_only_for_the_calibrated_model_and_base_dtype():
    assert resolve_mixed_kv_mode(None, text_config()) == "balanced"
    assert resolve_mixed_kv_mode(None, text_config(), "bfloat16") == "balanced"
    assert resolve_mixed_kv_mode(None, text_config(), "fp8") == "off"
    assert resolve_mixed_kv_mode(None, text_config(hidden_size=2048)) == "off"
    assert resolve_mixed_kv_mode(None, None) == "off"
    assert resolve_mixed_kv_mode("off", text_config()) == "off"


@pytest.mark.parametrize(
    "changes",
    [
        {"model_type": "qwen3_next"},
        {"num_hidden_layers": 40},
        {"hidden_size": 2048},
        {"num_key_value_heads": 8},
        {"head_dim": 128},
        {"num_attention_heads": 32},
        {"layer_types": ["full_attention"] * 32},
    ],
)
def test_explicit_profiles_reject_uncalibrated_model_layout(changes):
    assert not supports_mixed_kv_profiles(text_config(**changes))
    with pytest.raises(ValueError, match="require Qwen3.5-9B"):
        resolve_mixed_kv_mode("balanced", text_config(**changes))


def test_explicit_profiles_reject_conflicting_global_dtype():
    with pytest.raises(ValueError, match="global quantized or FP16"):
        resolve_mixed_kv_mode("gentle", text_config(), "float16")
    with pytest.raises(ValueError, match="global quantized or FP16"):
        resolve_mixed_kv_mode("aggressive", text_config(), "fp8")


def test_unknown_mode_is_rejected():
    with pytest.raises(ValueError, match="Unknown mixed KV mode"):
        get_mixed_kv_quantized_branches("unknown")
    with pytest.raises(ValueError, match="Unknown mixed KV mode"):
        resolve_mixed_kv_mode("unknown", text_config())


def runtime_config(**cache_updates):
    import torch

    cache = SimpleNamespace(
        **(
            dict(
                kv_cache_mixed_mode=None,
                cache_dtype="auto",
                kv_cache_dtype_skip_layers=[],
                mamba_cache_dtype="auto",
                mamba_ssm_cache_dtype="auto",
            )
            | cache_updates
        )
    )
    return SimpleNamespace(
        cache_config=cache,
        model_config=SimpleNamespace(
            hf_text_config=text_config(), dtype=torch.bfloat16
        ),
        attention_config=SimpleNamespace(backend=None),
    )


def test_profile_resolution_sets_native_backend_and_preserves_gdn_precision():
    from vllm.config.vllm import VllmConfig
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    config = runtime_config()
    VllmConfig._resolve_mixed_kv_profile(config)
    assert config.cache_config.kv_cache_mixed_mode == "balanced"
    assert config.cache_config.cache_dtype == "bfloat16"
    assert config.cache_config.mamba_cache_dtype == "bfloat16"
    assert config.cache_config.mamba_ssm_cache_dtype == "float32"
    assert config.attention_config.backend == AttentionBackendEnum.TRITON_ATTN


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"kv_cache_dtype_skip_layers": ["31"]}, "skip-layers"),
        ({"mamba_cache_dtype": "float16"}, "BF16 GDN conv"),
        ({"mamba_ssm_cache_dtype": "bfloat16"}, "FP32 GDN recurrent"),
    ],
)
def test_profile_rejects_conflicting_gdn_and_layer_overrides(changes, message):
    from vllm.config.vllm import VllmConfig

    config = runtime_config(kv_cache_mixed_mode="balanced", **changes)
    with pytest.raises(ValueError, match=message):
        VllmConfig._resolve_mixed_kv_profile(config)


def test_off_and_non_bf16_automatic_mode_preserve_previous_behavior():
    import torch

    from vllm.config.vllm import VllmConfig

    config = runtime_config(kv_cache_mixed_mode="off", mamba_ssm_cache_dtype="bfloat16")
    VllmConfig._resolve_mixed_kv_profile(config)
    assert config.cache_config.mamba_ssm_cache_dtype == "bfloat16"
    assert config.attention_config.backend is None
    config = runtime_config()
    config.model_config.dtype = torch.float16
    VllmConfig._resolve_mixed_kv_profile(config)
    assert config.cache_config.kv_cache_mixed_mode == "off"
    assert config.cache_config.mamba_ssm_cache_dtype == "auto"


def test_profile_changes_cache_graph_hash():
    from vllm.config.cache import CacheConfig

    hashes = {
        CacheConfig(kv_cache_mixed_mode=mode).compute_hash()
        for mode in ("off", "gentle", "balanced", "aggressive")
    }
    assert len(hashes) == 4


@pytest.mark.parametrize("mode", [None, "off", "gentle", "balanced", "aggressive"])
def test_cli_exposes_all_profile_modes_and_automatic_default(mode, monkeypatch):
    from vllm.engine.arg_utils import EngineArgs
    from vllm.platforms import current_platform
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    # Parsing configuration should be testable without any accelerators.
    monkeypatch.setattr(current_platform, "device_type", "cpu")
    parser = EngineArgs.add_cli_args(FlexibleArgumentParser())
    arguments = [] if mode is None else ["--kv-cache-mixed-mode", mode]
    parsed = parser.parse_args(arguments)
    assert parsed.kv_cache_mixed_mode == mode
    assert EngineArgs.from_cli_args(parsed).kv_cache_mixed_mode == mode


def test_explicit_profile_rejects_incompatible_attention_backend():
    from vllm.config.vllm import VllmConfig
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    config = runtime_config(kv_cache_mixed_mode="balanced")
    config.attention_config.backend = AttentionBackendEnum.FLASH_ATTN
    with pytest.raises(ValueError, match="require TRITON_ATTN"):
        VllmConfig._resolve_mixed_kv_profile(config)
