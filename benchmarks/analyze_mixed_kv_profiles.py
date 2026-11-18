# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare real concurrency measurements for the four native KV profiles."""

import argparse
import csv
import json
import math
from pathlib import Path

MODES = ("off", "gentle", "balanced", "aggressive")
LABELS = {"off": "BF16基线", "gentle": "缓和", "balanced": "均衡", "aggressive": "激进"}
EXPECTED_BRANCHES = {"off": 0, "gentle": 3, "balanced": 4, "aggressive": 6}
MIB = 2**20


def check(condition, message):
    if not condition:
        raise ValueError(message)


def finite(value, label, *, minimum=0):
    check(isinstance(value, (int, float)) and math.isfinite(value), f"Invalid {label}")
    check(value >= minimum, f"Negative {label}")
    return value


def read_json(path):
    return json.loads(Path(path).read_text())


def save_json(path, data):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    temporary.replace(path)


def cache_breakdown(case):
    """Keep pool reservation, occupied pages and page-rounded payload separate."""
    peak = case.get("peak_scheduled_cache")
    check(peak is not None, f"No runtime cache measurement: {case['name']}")
    physical = finite(peak["active_physical_page_bytes"], "physical page bytes")
    payload = finite(peak["active_page_payload_bytes"], "page payload bytes")
    reserved = finite(peak["reserved_pool_bytes"], "reserved pool bytes")
    check(payload <= physical <= reserved, "Payload/page/pool byte ordering is invalid")
    check(
        peak["planned_pool_bytes"] == reserved, "Planned and real tensor storage differ"
    )
    active = int(peak["active_requests"])
    check(active > 0, "Peak cache snapshot has no scheduled requests")
    padding = peak["active_page_padding_and_unused_layer_bytes"]
    check(physical - payload == padding, "Page padding accounting is inconsistent")
    fa = gdn = other = 0
    for group in peak["groups"]:
        blocks = group["active_manager_blocks"]
        expected_group_payload = 0
        for layer in group["layers"]:
            value = blocks * layer["payload_page_bytes"]
            expected_group_payload += value
            if layer["type"] == "MambaSpec":
                gdn += value
            elif "head_size" in layer:
                fa += value
            else:
                other += value
        check(
            expected_group_payload == group["active_page_payload_bytes"],
            "Group page payload is inconsistent",
        )
    check(fa + gdn + other == payload, "FA/GDN payload split is inconsistent")
    workers = [
        worker
        for snapshot in case.get("cache_snapshots", [])
        for worker in snapshot["state"].get("workers", [])
    ]
    maximum = max((int(w["active_requests"]) for w in workers), default=active)
    check(
        maximum <= case["concurrency"],
        "Observed scheduled concurrency exceeds client concurrency",
    )
    return {
        "reserved_pool_bytes": reserved,
        "peak_active_physical_page_bytes": physical,
        "page_rounded_payload_bytes_at_peak": payload,
        "fa_page_payload_bytes_at_peak": fa,
        "gdn_page_payload_bytes_at_peak": gdn,
        "other_page_payload_bytes_at_peak": other,
        "padding_and_unused_layer_bytes_at_peak": padding,
        "active_requests_at_physical_peak": active,
        "maximum_observed_active_requests": maximum,
        "physical_page_bytes_per_active_request_at_peak": physical / active,
        "pool_manager_blocks": int(peak["num_blocks"]),
        "occupied_manager_blocks_at_peak": int(peak["active_manager_blocks"]),
        "active_scope": peak.get("active_scope", "scheduled requests"),
        "exact_token_resident_KV_bytes_measured": False,
    }


def summarize_case(mode, case):
    check(case["requests"] == len(case["per_request"]), "Request count mismatch")
    check(
        case["output_tokens"] == sum(r["output_tokens"] for r in case["per_request"]),
        "Output token count mismatch",
    )
    seconds = finite(case["wall_seconds"], "wall time", minimum=1e-12)
    expected_tps = case["output_tokens"] / seconds
    check(
        math.isclose(expected_tps, case["output_tokens_per_second"], rel_tol=1e-9),
        "Throughput differs from raw token count",
    )
    prompt_counts = [r.get("prompt_tokens") for r in case["per_request"]]
    prompt_complete = all(v is not None for v in prompt_counts)
    return {
        "mode": mode,
        "case": case["name"],
        "client_concurrency": case["concurrency"],
        "requests": case["requests"],
        "output_tokens": case["output_tokens"],
        "prompt_tokens_min": min(prompt_counts) if prompt_complete else None,
        "prompt_tokens_max": max(prompt_counts) if prompt_complete else None,
        "wall_seconds": seconds,
        "output_tokens_per_second": expected_tps,
        "requests_per_second": case["requests_per_second"],
        "ttft_mean_seconds": case["ttft_seconds"]["mean"]
        if case["ttft_seconds"]
        else None,
        "ttft_p95_seconds": case["ttft_seconds"]["p95"]
        if case["ttft_seconds"]
        else None,
        "tpot_mean_seconds": case["tpot_seconds"]["mean"]
        if case["tpot_seconds"]
        else None,
        "tpot_p95_seconds": case["tpot_seconds"]["p95"]
        if case["tpot_seconds"]
        else None,
        **cache_breakdown(case),
    }


def compare_to_baseline(current, baseline):
    same_workload = all(
        current[field] == baseline[field]
        for field in (
            "case",
            "client_concurrency",
            "requests",
            "output_tokens",
            "prompt_tokens_min",
            "prompt_tokens_max",
        )
    )
    check(same_workload, "Compared modes did not receive the same workload")
    same_at_peak = (
        current["active_requests_at_physical_peak"]
        == baseline["active_requests_at_physical_peak"]
    )
    same_maximum = (
        current["maximum_observed_active_requests"]
        == baseline["maximum_observed_active_requests"]
    )
    base_physical = baseline["peak_active_physical_page_bytes"]
    return {
        "same_client_workload": same_workload,
        "same_observed_active_requests_at_peak": same_at_peak,
        "same_maximum_observed_active_requests": same_maximum,
        "peak_occupancy_comparison_scope": (
            "same workload and observed active count; "
            "peak sequence positions can differ"
            if same_at_peak and same_maximum
            else "same client workload with different observed active scheduling; "
            "saturation affected"
        ),
        "matched_exact_token_footprint_claimed": False,
        "output_throughput_ratio_vs_off": current["output_tokens_per_second"]
        / baseline["output_tokens_per_second"],
        "peak_physical_page_reduction_fraction_vs_off": (
            base_physical - current["peak_active_physical_page_bytes"]
        )
        / base_physical,
        "reserved_pool_reduction_fraction_vs_off": 1
        - current["reserved_pool_bytes"] / baseline["reserved_pool_bytes"],
        "per_active_request_page_reduction_fraction_vs_off": 1
        - current["physical_page_bytes_per_active_request_at_peak"]
        / baseline["physical_page_bytes_per_active_request_at_peak"],
    }


def analyze(input_dir, allow_partial=False):
    input_dir = Path(input_dir)
    data = {}
    for mode in MODES:
        path = input_dir / f"{mode}.json"
        if not path.exists():
            check(allow_partial, f"Missing benchmark file: {path}")
            continue
        item = read_json(path)
        check(item["mode"] == mode, f"Mode/file mismatch: {path}")
        check(
            item["configuration"]["mode"] == mode,
            "Runtime mode differs from benchmark label",
        )
        check(
            len(item["configuration"]["quantized_branches"]) == EXPECTED_BRANCHES[mode],
            "Runtime profile branch count mismatch",
        )
        check(
            item.get("status") == "VALID" or allow_partial,
            f"Incomplete benchmark: {mode}",
        )
        check(
            len(item["configuration"].get("workers", [])) == 1,
            "This report expects one GPU worker",
        )
        data[mode] = item
    check("off" in data, "BF16 off baseline is required")
    base_args = data["off"]["arguments"]
    for mode, item in data.items():
        for name in (
            "model",
            "served_model",
            "num_requests",
            "prompt_lengths",
            "output_len",
            "concurrency",
            "image",
        ):
            check(
                item["arguments"].get(name) == base_args.get(name),
                f"Different benchmark argument {name}: {mode}",
            )
    rows = []
    baseline = {}
    for mode in MODES:
        if mode not in data:
            continue
        seen = set()
        for case in data[mode]["cases"]:
            key = (case["name"], case["concurrency"])
            check(key not in seen, f"Duplicate case: {mode} {key}")
            seen.add(key)
            row = summarize_case(mode, case)
            if mode == "off":
                baseline[key] = row
            else:
                check(key in baseline, f"No matching baseline: {key}")
                row["comparison_to_off"] = compare_to_baseline(row, baseline[key])
            rows.append(row)
        if not allow_partial:
            check(seen == set(baseline), f"Incomplete case matrix for {mode}")
    complete = len(data) == len(MODES) and all(
        d.get("status") == "VALID" for d in data.values()
    )
    return {
        "status": "VALID" if complete else "PARTIAL",
        "mode_count": len(data),
        "case_count": len(rows),
        "metric_scope": "one GPU worker; sampled scheduled-request page occupancy",
        "native_quantization": "per token/head INT8, one FP32 scale per 256 channels",
        "native_saving_bytes_per_quantized_branch_per_token": 1008,
        "old_G128_QDQ_saving_bytes_per_branch_per_token": 992,
        "rows": rows,
        "limitations": [
            "缓存池预留由GPU预算驱动，不能用总显存不变认定量化未生效。",
            "活跃物理页来自采样时刻的调度请求；空闲prefix缓存页不计入此处。",
            "payload按已分配页容量计算，包含FA尾页空位，不是精确逐token驻留字节。",
            "不同采样峰值可能对应不同序列位置；活跃请求数不同时需结合调度饱和解释。",
            "TPOT由流式内容事件与最终输出token数计算；监控RPC开销在各模式保持一致。",
            (
                "当前原生per-head INT8与此前G128 Q/DQ数值协议不同，"
                "不据此宣称任务准确率不变。"
            ),
        ],
        "configuration": {mode: item["configuration"] for mode, item in data.items()},
        "benchmark_arguments": base_args,
    }


def write_report(output_dir, summary):
    output_dir = Path(output_dir)

    def md_row(values):
        return "| " + " | ".join(str(v) for v in values) + " |"

    def metric(value, multiplier=1):
        return f"{value * multiplier:.3f}" if value is not None else "缺失"

    headers = [
        "模式",
        "请求",
        "客户端并发",
        "观察到最大活跃数",
        "输出token/s",
        "TTFT均值秒",
        "TPOT均值毫秒",
        "峰值物理页MiB",
        "同时活跃数",
        "FA页payload MiB",
        "GDN页payload MiB",
        "padding/空置层MiB",
        "池预留MiB",
    ]
    lines = [
        "# 原生混合KV：高并发与实际缓存页测量",
        "",
        f"状态：{summary['status']}。缓存池预留、调度中请求占用的物理页，以及页容量payload分别统计。",
        "",
        md_row(headers),
        md_row(["---", "---", *(["---:"] * 11)]),
    ]
    for row in summary["rows"]:
        lines.append(
            md_row(
                [
                    LABELS[row["mode"]],
                    row["case"],
                    row["client_concurrency"],
                    row["maximum_observed_active_requests"],
                    f"{row['output_tokens_per_second']:.2f}",
                    metric(row["ttft_mean_seconds"]),
                    metric(row["tpot_mean_seconds"], 1000),
                    f"{row['peak_active_physical_page_bytes'] / MIB:.2f}",
                    row["active_requests_at_physical_peak"],
                    f"{row['fa_page_payload_bytes_at_peak'] / MIB:.2f}",
                    f"{row['gdn_page_payload_bytes_at_peak'] / MIB:.2f}",
                    f"{row['padding_and_unused_layer_bytes_at_peak'] / MIB:.2f}",
                    f"{row['reserved_pool_bytes'] / MIB:.2f}",
                ]
            )
        )
    lines += [
        "",
        "## 与BF16基线的同工作负载比较",
        "",
        "相同并发、输入和输出长度下比较。物理页峰值对应的活跃请求数、序列位置可能不同；下表只报告观察值，不称为精确同token足迹节省。",
        "",
        md_row(["模式", "请求", "并发", "吞吐比", "峰值物理页下降", "活跃数均匹配"]),
        "|---|---|---:|---:|---:|---|",
    ]
    for row in summary["rows"]:
        if "comparison_to_off" not in row:
            continue
        c = row["comparison_to_off"]
        matched = (
            c["same_observed_active_requests_at_peak"]
            and c["same_maximum_observed_active_requests"]
        )
        lines.append(
            md_row(
                [
                    LABELS[row["mode"]],
                    row["case"],
                    row["client_concurrency"],
                    f"{c['output_throughput_ratio_vs_off']:.3f}",
                    f"{100 * c['peak_physical_page_reduction_fraction_vs_off']:+.2f}%",
                    "是" if matched else "否，含调度差异",
                ]
            )
        )
    lines += ["", "## 口径与限制", ""]
    lines.extend(f"- {line}" for line in summary["limitations"])
    lines += [
        "",
        (
            "原生INT8每个量化K或V分支节省1008 B/token；此前G128模拟为992 B/token。"
            "GDN和分页padding已在实际页测量中单列。没有用预留池大小替代活跃页，"
            "也没有从单次峰值推断固定百分比的真实驻留KV节省。"
        ),
        "",
    ]
    (output_dir / "mixed_kv_profile_report.md").write_text("\n".join(lines))


def write_plot(output_dir, summary):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    keys = sorted({(r["case"], r["client_concurrency"]) for r in summary["rows"]})
    lookup = {
        (r["mode"], r["case"], r["client_concurrency"]): r for r in summary["rows"]
    }
    colors = {
        "off": "#555555",
        "gentle": "#2266aa",
        "balanced": "#dd8833",
        "aggressive": "#aa3377",
    }
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), constrained_layout=True)
    fields = (
        "output_tokens_per_second",
        "peak_active_physical_page_bytes",
        "maximum_observed_active_requests",
    )
    labels = (
        "Output tokens/s",
        "Peak scheduled physical pages (MiB)",
        "Maximum observed active requests",
    )
    for mi, mode in enumerate(MODES):
        for axis, field, label in zip(axes, fields, labels):
            x, y = [], []
            for i, key in enumerate(keys):
                row = lookup.get((mode, *key))
                if row is not None:
                    x.append(i + (mi - 1.5) * 0.18)
                    y.append(
                        row[field] / MIB if field.endswith("_bytes") else row[field]
                    )
            if x:
                axis.bar(x, y, width=0.17, label=mode, color=colors[mode])
            axis.set_ylabel(label)
    for axis in axes:
        axis.set_xticks(
            range(len(keys)),
            [f"{name}\nc={c}" for name, c in keys],
            rotation=25,
            ha="right",
        )
        axis.grid(axis="y", alpha=0.2)
    axes[0].legend()
    fig.savefig(Path(output_dir) / "mixed_kv_profile_comparison.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    summary = analyze(args.input_dir, args.allow_partial)
    output = Path(args.input_dir)
    save_json(output / "mixed_kv_profile_summary.json", summary)
    write_report(output, summary)
    write_plot(output, summary)
    flat = [{**r, **r.get("comparison_to_off", {})} for r in summary["rows"]]
    for r in flat:
        r.pop("comparison_to_off", None)
    with (output / "mixed_kv_profile_cases.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=list(dict.fromkeys(k for row in flat for k in row))
        )
        writer.writeheader()
        writer.writerows(flat)
    print(
        f"{summary['status']}: analyzed {summary['case_count']} cases "
        f"across {summary['mode_count']} modes"
    )


if __name__ == "__main__":
    main()
