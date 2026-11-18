# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Model-specific, fixed K/V precision profiles for Qwen3.5-9B."""

from typing import Any, Literal

MixedKVMode = Literal["off", "gentle", "balanced", "aggressive"]

FULL_ATTENTION_LAYERS = (3, 7, 11, 15, 19, 23, 27, 31)
_EXPECTED_LAYER_TYPES = tuple(
    "full_attention" if layer in FULL_ATTENTION_LAYERS else "linear_attention"
    for layer in range(32)
)
_QUANTIZED_BRANCHES = {
    "off": (),
    "gentle": ((27, "K"), (31, "K"), (31, "V")),
    "balanced": ((23, "V"), (27, "K"), (31, "K"), (31, "V")),
    "aggressive": (
        (23, "K"),
        (23, "V"),
        (27, "K"),
        (27, "V"),
        (31, "K"),
        (31, "V"),
    ),
}
_CACHE_DTYPES = {
    (16, 16): "bfloat16",
    (8, 16): "int8_k_bf16_v_per_token_head",
    (16, 8): "bf16_k_int8_v_per_token_head",
    (8, 8): "int8_per_token_head",
}


def supports_mixed_kv_profiles(text_config: Any) -> bool:
    """Match the decoder geometry used to calibrate the three fixed profiles."""
    expected = {
        "model_type": "qwen3_5_text",
        "num_hidden_layers": 32,
        "hidden_size": 4096,
        "num_attention_heads": 16,
        "num_key_value_heads": 4,
        "head_dim": 256,
    }
    return (
        all(getattr(text_config, key, None) == value for key, value in expected.items())
        and tuple(getattr(text_config, "layer_types", ())) == _EXPECTED_LAYER_TYPES
    )


def resolve_mixed_kv_mode(
    mode: MixedKVMode | None,
    text_config: Any,
    cache_dtype: str = "auto",
) -> MixedKVMode:
    """Resolve automatic model defaults and reject incompatible explicit modes.

    An omitted mode selects balanced for the calibrated decoder geometry and
    an ordinary BF16 cache. Other models or explicitly quantized global caches
    retain their existing behavior. Explicit profiles require compatible models.
    """
    if mode is not None and mode not in _QUANTIZED_BRANCHES:
        raise ValueError(f"Unknown mixed KV mode: {mode!r}")
    compatible = supports_mixed_kv_profiles(text_config)
    if mode is None:
        return (
            "balanced" if compatible and cache_dtype in ("auto", "bfloat16") else "off"
        )
    if mode == "off":
        return "off"
    if not compatible:
        raise ValueError(
            "Mixed KV profiles require Qwen3.5-9B with 32 decoder layers, "
            "4 KV heads, head dimension 256 and its calibrated hybrid layout. "
            "Use --kv-cache-mixed-mode off for other models."
        )
    if cache_dtype not in ("auto", "bfloat16"):
        raise ValueError(
            "--kv-cache-mixed-mode cannot be combined with a global quantized "
            "or FP16 --kv-cache-dtype. Use auto or bfloat16 for the base cache."
        )
    return mode


def get_mixed_kv_quantized_branches(
    mode: MixedKVMode | None,
) -> tuple[tuple[int, str], ...]:
    """Return the fixed layer/branch mask without fitting runtime thresholds."""
    if mode is None:
        mode = "off"
    try:
        return _QUANTIZED_BRANCHES[mode]
    except KeyError as exc:
        raise ValueError(f"Unknown mixed KV mode: {mode!r}") from exc


def get_mixed_kv_layer_bits(
    mode: MixedKVMode | None, layer_idx: int
) -> tuple[int, int]:
    """Return K/V bits for a zero-based decoder layer."""
    targets = get_mixed_kv_quantized_branches(mode)
    return (
        8 if (layer_idx, "K") in targets else 16,
        8 if (layer_idx, "V") in targets else 16,
    )


def get_mixed_kv_layer_dtype(mode: MixedKVMode | None, layer_idx: int) -> str:
    """Return the native attention cache dtype for one decoder layer."""
    return _CACHE_DTYPES[get_mixed_kv_layer_bits(mode, layer_idx)]
