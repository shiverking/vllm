# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check mixed-cache fixed-prefix immutability through the HTTP API.

Run only after concurrency benchmarks have finished. The test makes normal A/B
requests, registers their shared text template, then runs fixed A -> B -> A.
Exact agreement is required between the two fixed A outputs. Normal/fixed
agreement is reported separately because different prefill chunking can change
BF16 near-tie decisions without implying mutation of the registered checkpoint.
"""

import argparse
import asyncio
import copy
import hashlib
import json
import time
import traceback
import uuid
from pathlib import Path

import aiohttp
import pybase64 as base64

PREFIX_SENTENCE = "校验说明：请只根据实际图片回答，不要把这段说明当作图像内容。"
QUESTION = "请用两句话客观描述图中主要对象及其位置关系。"


def image_url(path):
    data = Path(path).read_bytes()
    return {"url": "data:image/jpeg;base64," + base64.b64encode(data).decode()}


def registration_body(model, image, *, repeats, max_tokens, seed, namespace):
    """Put a shared, image-independent text prefix before exactly one image."""
    return {
        "model": model,
        "messages": [
            {"role": "system", "content": PREFIX_SENTENCE * repeats},
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": image, "uuid": uuid.uuid4().hex},
                    {"type": "text", "text": QUESTION},
                ],
            },
        ],
        "chat_template_kwargs": {"enable_thinking": False},
        "temperature": 0,
        "max_tokens": max_tokens,
        "seed": seed,
        "stream": False,
        "n": 1,
        "cache_salt": namespace,
    }


def normal_body(template, image, namespace):
    """Give the control a separate cache namespace and fresh encoder UUID."""
    result = copy.deepcopy(template)
    result["cache_salt"] = namespace
    for message in result["messages"]:
        if isinstance(message.get("content"), list):
            for part in message["content"]:
                if part.get("type") == "image_url":
                    part["image_url"] = image
                    part["uuid"] = uuid.uuid4().hex
    return result


def completion_text(response):
    if len(response.get("choices", [])) != 1:
        raise ValueError("Expected exactly one completion choice")
    text = response["choices"][0]["message"].get("content")
    if not isinstance(text, str) or not text:
        raise ValueError("Expected nonempty completion text with thinking disabled")
    return text


def compare_text(left, right):
    """Describe text agreement without treating normal/fixed divergence as failure."""
    shared = 0
    for a, b in zip(left, right):
        if a != b:
            break
        shared += 1
    return {
        "exact_text_match": left == right,
        "common_prefix_characters": shared,
        "left_characters": len(left),
        "right_characters": len(right),
    }


async def request_json(session, method, url, body=None, *, expected=200):
    started = time.perf_counter()
    async with session.request(method, url, json=body) as response:
        value = await response.json(content_type=None)
        if response.status != expected:
            raise RuntimeError(f"{method} {url}: HTTP {response.status}: {value}")
    return value, time.perf_counter() - started


async def wait_idle(session, base_url, prefix_id, timeout=15):
    deadline = time.perf_counter() + timeout
    while True:
        value, _ = await request_json(
            session, "GET", f"{base_url}/v1/fixed-prefixes/{prefix_id}"
        )
        if value.get("state") != "ready":
            raise RuntimeError(f"Registered prefix lost ready state: {value}")
        if value.get("active_requests") == 0:
            return value
        if time.perf_counter() >= deadline:
            raise RuntimeError(f"Prefix users did not drain: {value}")
        await asyncio.sleep(0.05)


async def run(args, result):
    base_url = args.base_url.rstrip("/")
    namespace = "mixed-prefix-smoke:" + uuid.uuid4().hex
    images = {"A": image_url(args.image_a), "B": image_url(args.image_b)}
    template = registration_body(
        args.served_model,
        images["A"],
        repeats=args.prefix_repeats,
        max_tokens=args.max_tokens,
        seed=args.seed,
        namespace=namespace,
    )
    prefix_id = None
    timeout = aiohttp.ClientTimeout(total=1800, sock_connect=30)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        config, _ = await request_json(
            session, "GET", base_url + "/v1/kv-cache/mixed-config?runtime=true"
        )
        result["configuration"] = config
        if args.expected_mode and config["mode"] != args.expected_mode:
            raise ValueError(
                f"Expected mode {args.expected_mode}, got {config['mode']}"
            )
        if config["mode"] != "off":
            blocks = {
                layer["block_size"]
                for worker in config.get("workers", [])
                for group in worker["groups"]
                for layer in group["layers"]
                if layer["type"] == "FullAttentionSpec"
            }
            if len(blocks) < 2:
                raise ValueError("Expected heterogeneous attention token page sizes")
            result["attention_block_sizes"] = sorted(blocks)
        result["normal"] = {}
        for label in ("A", "B"):
            response, seconds = await request_json(
                session,
                "POST",
                base_url + "/v1/chat/completions",
                normal_body(template, images[label], namespace + ":normal:" + label),
            )
            result["normal"][label] = {"response": response, "seconds": seconds}
            completion_text(response)
        try:
            status, seconds = await request_json(
                session, "POST", base_url + "/v1/fixed-prefixes", template
            )
            prefix_id = status.get("prefix_id")
            if not prefix_id or status.get("state") != "ready":
                raise RuntimeError(
                    f"Registration failed to produce a ready prefix: {status}"
                )
            result["registration"] = {"status": status, "seconds": seconds}
            result["fixed"] = {}
            for step, label in (("A1", "A"), ("B", "B"), ("A2", "A")):
                body = {
                    "prefix_id": prefix_id,
                    "image_url": images[label],
                    "uuid": uuid.uuid4().hex,
                    "max_tokens": args.max_tokens,
                    "temperature": 0,
                    "seed": args.seed,
                }
                response, seconds = await request_json(
                    session, "POST", base_url + "/v1/fixed-prefix/completions", body
                )
                result["fixed"][step] = {"response": response, "seconds": seconds}
                completion_text(response)
                result["fixed"][step]["idle_status"] = await wait_idle(
                    session, base_url, prefix_id
                )
            a1 = completion_text(result["fixed"]["A1"]["response"])
            a2 = completion_text(result["fixed"]["A2"]["response"])
            result["fixed_A_before_after_B"] = compare_text(a1, a2)
            if a1 != a2:
                raise AssertionError("Fixed A output changed after running B")
            result["normal_vs_fixed"] = {
                label: compare_text(
                    completion_text(result["normal"][label]["response"]),
                    completion_text(result["fixed"][step]["response"]),
                )
                for label, step in (("A", "A1"), ("B", "B"))
            }
            result["final_idle_status"] = await wait_idle(session, base_url, prefix_id)
        finally:
            if prefix_id is not None:
                try:
                    removed, _ = await request_json(
                        session, "DELETE", f"{base_url}/v1/fixed-prefixes/{prefix_id}"
                    )
                    result["unregistration"] = removed
                    if removed.get("state") != "removed":
                        raise RuntimeError(
                            "Unregistration did not remove the checkpoint"
                        )
                    missing, _ = await request_json(
                        session,
                        "GET",
                        f"{base_url}/v1/fixed-prefixes/{prefix_id}",
                        expected=404,
                    )
                    result["status_after_unregistration"] = missing
                except Exception as exc:
                    result["cleanup_error"] = str(exc)
                    raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--served-model", default="qwen35-9b")
    parser.add_argument("--expected-mode", default="balanced")
    parser.add_argument("--image-a", required=True)
    parser.add_argument("--image-b", required=True)
    parser.add_argument("--prefix-repeats", type=int, default=64)
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--seed", type=int, default=20261117)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    result = {
        "status": "RUNNING",
        "purpose": "fixed A -> B -> A immutability with heterogeneous native KV pages",
        "normal_control": "separate cache salts and fresh image UUIDs",
        "comparison_scope": (
            "decoded greedy text; normal/fixed divergence is reported, "
            "not assumed impossible"
        ),
        "images": {
            label: {
                "path": str(Path(path).resolve()),
                "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
            }
            for label, path in (("A", args.image_a), ("B", args.image_b))
        },
    }
    try:
        asyncio.run(run(args, result))
        result["status"] = "VALID"
    except Exception:
        result.update(status="FAILED", failure_detail=traceback.format_exc())
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "output": str(output)}))
    return 0 if result["status"] == "VALID" else 1


if __name__ == "__main__":
    raise SystemExit(main())
