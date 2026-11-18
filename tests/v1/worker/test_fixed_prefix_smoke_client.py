# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import importlib.util
from pathlib import Path

CLIENT = Path(__file__).resolve().parents[3] / (
    "examples/online_serving/smoke_fixed_prefix_mixed_kv.py"
)
SPEC = importlib.util.spec_from_file_location("mixed_prefix_smoke_client", CLIENT)
assert SPEC is not None and SPEC.loader is not None
client = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(client)


def test_registration_has_one_image_and_static_prefix_before_it():
    body = client.registration_body(
        "model", {"url": "image-a"}, repeats=3, max_tokens=32, seed=7, namespace="fixed"
    )
    assert body["messages"][0]["content"] == client.PREFIX_SENTENCE * 3
    parts = body["messages"][1]["content"]
    assert [p["type"] for p in parts] == ["image_url", "text"]
    assert parts[0]["image_url"] == {"url": "image-a"}
    assert (
        body["temperature"] == 0
        and body["chat_template_kwargs"]["enable_thinking"] is False
    )


def test_normal_controls_do_not_reuse_registered_namespace_or_encoder_uuid():
    original = client.registration_body(
        "model", {"url": "image-a"}, repeats=3, max_tokens=32, seed=7, namespace="fixed"
    )
    changed = client.normal_body(original, {"url": "image-b"}, "normal-b")
    assert changed["cache_salt"] == "normal-b"
    assert (
        changed["messages"][1]["content"][0]["uuid"]
        != original["messages"][1]["content"][0]["uuid"]
    )
    assert changed["messages"][1]["content"][0]["image_url"] == {"url": "image-b"}
    assert original["messages"][1]["content"][0]["image_url"] == {"url": "image-a"}


def test_normal_fixed_near_tie_divergence_is_reported_without_claiming_corruption():
    comparison = client.compare_text("一只猫站在台面上。", "一只猫位于台面上。")
    assert not comparison["exact_text_match"]
    assert comparison["common_prefix_characters"] == 3
    assert client.compare_text("相同内容", "相同内容")["exact_text_match"]
