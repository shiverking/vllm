# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Protect the distinction between reserved pools and active cache pages."""

import copy
import importlib.util
import json
from pathlib import Path

import pytest

PATH = Path(__file__).resolve().parents[2] / "benchmarks/analyze_mixed_kv_profiles.py"
SPEC = importlib.util.spec_from_file_location("mixed_kv_bench_analysis", PATH)
assert SPEC is not None and SPEC.loader is not None
analysis = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(analysis)


def case():
    worker = {
        "active_physical_page_bytes": 6000,
        "active_page_payload_bytes": 4000,
        "reserved_pool_bytes": 10000,
        "planned_pool_bytes": 10000,
        "active_page_padding_and_unused_layer_bytes": 2000,
        "active_requests": 2,
        "num_blocks": 10,
        "active_manager_blocks": 6,
        "groups": [
            {
                "active_manager_blocks": 2,
                "active_page_payload_bytes": 2000,
                "layers": [
                    {
                        "type": "FullAttentionSpec",
                        "head_size": 256,
                        "payload_page_bytes": 1000,
                    }
                ],
            },
            {
                "active_manager_blocks": 4,
                "active_page_payload_bytes": 2000,
                "layers": [{"type": "MambaSpec", "payload_page_bytes": 500}],
            },
        ],
    }
    return {
        "name": "text_512",
        "concurrency": 2,
        "requests": 2,
        "wall_seconds": 2.0,
        "output_tokens": 8,
        "output_tokens_per_second": 4.0,
        "requests_per_second": 1.0,
        "ttft_seconds": {"mean": 0.1, "p95": 0.2},
        "tpot_seconds": {"mean": 0.01, "p95": 0.02},
        "per_request": [{"output_tokens": 4, "prompt_tokens": 512}] * 2,
        "peak_scheduled_cache": worker,
        "cache_snapshots": [{"state": {"workers": [worker]}}],
    }


def test_memory_breakdown_counts_gdn_and_padding_without_claiming_resident_tokens():
    result = analysis.cache_breakdown(case())
    assert result["reserved_pool_bytes"] == 10000
    assert result["peak_active_physical_page_bytes"] == 6000
    assert result["fa_page_payload_bytes_at_peak"] == 2000
    assert result["gdn_page_payload_bytes_at_peak"] == 2000
    assert result["padding_and_unused_layer_bytes_at_peak"] == 2000
    assert not result["exact_token_resident_KV_bytes_measured"]


def test_equal_pool_reservation_can_have_lower_active_pages():
    old = analysis.summarize_case("off", case())
    new_case = case()
    new_case["peak_scheduled_cache"]["active_physical_page_bytes"] = 5000
    new_case["peak_scheduled_cache"]["active_page_padding_and_unused_layer_bytes"] = (
        1000
    )
    new = analysis.summarize_case("balanced", new_case)
    result = analysis.compare_to_baseline(new, old)
    assert result["reserved_pool_reduction_fraction_vs_off"] == 0
    assert result["peak_physical_page_reduction_fraction_vs_off"] == pytest.approx(
        1 / 6
    )
    assert not result["matched_exact_token_footprint_claimed"]


def test_different_active_counts_flag_scheduling_confound():
    old = analysis.summarize_case("off", case())
    changed = case()
    changed["peak_scheduled_cache"]["active_requests"] = 1
    new = analysis.summarize_case("balanced", changed)
    result = analysis.compare_to_baseline(new, old)
    assert not result["same_observed_active_requests_at_peak"]
    assert "saturation affected" in result["peak_occupancy_comparison_scope"]


def test_wrong_workload_or_byte_accounting_is_rejected():
    old = analysis.summarize_case("off", case())
    new = copy.deepcopy(old)
    new["output_tokens"] += 1
    with pytest.raises(ValueError, match="same workload"):
        analysis.compare_to_baseline(new, old)
    changed = case()
    changed["peak_scheduled_cache"]["active_page_payload_bytes"] = 7000
    with pytest.raises(ValueError, match="ordering"):
        analysis.cache_breakdown(changed)


def test_full_matrix_preserves_equal_cost_workload_and_mode_identity(tmp_path):
    arguments = {
        "model": "model",
        "served_model": "name",
        "num_requests": 2,
        "prompt_lengths": [512],
        "output_len": 4,
        "concurrency": [2],
        "image": None,
    }
    for mode in analysis.MODES:
        item = {
            "status": "VALID",
            "mode": mode,
            "arguments": arguments,
            "configuration": {
                "mode": mode,
                "quantized_branches": list(range(analysis.EXPECTED_BRANCHES[mode])),
                "workers": [case()["peak_scheduled_cache"]],
            },
            "cases": [case()],
        }
        (tmp_path / f"{mode}.json").write_text(json.dumps(item))
    result = analysis.analyze(tmp_path)
    assert result["status"] == "VALID" and result["case_count"] == 4
    assert result["native_saving_bytes_per_quantized_branch_per_token"] == 1008
    assert result["old_G128_QDQ_saving_bytes_per_branch_per_token"] == 992
    bad = json.loads((tmp_path / "balanced.json").read_text())
    bad["arguments"]["output_len"] = 8
    (tmp_path / "balanced.json").write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="benchmark argument"):
        analysis.analyze(tmp_path)
