# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HTTP concurrency and real cache-page measurements for fixed KV profiles.

Run against one server at a time, then compare the JSON artifacts. The server's
cache pool is intentionally distinguished from occupied pages and raw payload.
"""

import argparse
import asyncio
import copy
import json
import time
import uuid
from contextlib import suppress
from pathlib import Path

import aiohttp
import numpy as np
import pybase64 as base64
from transformers import AutoTokenizer


def summarize(values):
    a = np.asarray(values, dtype=float)
    return (
        {
            "mean": float(a.mean()),
            "p50": float(np.median(a)),
            "p95": float(np.quantile(a, 0.95)),
            "max": float(a.max()),
        }
        if len(a)
        else None
    )


async def get_json(session, url):
    async with session.get(url) as response:
        response.raise_for_status()
        return await response.json()


async def request_one(session, url, body, semaphore, index):
    async with semaphore:
        if "messages" in body:
            body = copy.deepcopy(body)
            for message in body["messages"]:
                for part in message.get("content", []):
                    if isinstance(part, dict) and part.get("type") == "image_url":
                        part["uuid"] = uuid.uuid4().hex
        start = time.perf_counter()
        events = []
        count = 0
        usage = None
        async with session.post(url, json=body) as response:
            response.raise_for_status()
            async for raw in response.content:
                line = raw.decode().strip()
                if not line.startswith("data:") or line == "data: [DONE]":
                    continue
                value = json.loads(line[5:].strip())
                if value.get("error"):
                    raise RuntimeError(value["error"])
                usage = value.get("usage") or usage
                for choice in value.get("choices", []):
                    content = choice.get("text")
                    if content is None:
                        content = choice.get("delta", {}).get("content")
                    if content:
                        events.append(time.perf_counter())
                        count += 1
        end = time.perf_counter()
        output = usage["completion_tokens"] if usage else count
        return {
            "request": index,
            "output_tokens": output,
            "prompt_tokens": usage.get("prompt_tokens") if usage else None,
            "seconds": end - start,
            "ttft_seconds": events[0] - start if events else None,
            "tpot_seconds": (events[-1] - events[0]) / (output - 1)
            if len(events) > 1 and output > 1
            else None,
        }


async def run_case(session, args, prompt, concurrency, name, image_body=None):
    body = {
        "model": args.served_model,
        "prompt": prompt,
        "temperature": 0,
        "max_tokens": args.output_len,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
        "seed": 20261117,
    }
    route = "/v1/completions"
    if image_body is not None:
        body.pop("prompt")
        body.update(image_body)
        route = "/v1/chat/completions"
    semaphore = asyncio.Semaphore(concurrency)
    # Warm the actual batch/context shape, including decode, before timing.
    warm_body = {**body, "max_tokens": 16}
    await asyncio.gather(
        *[
            request_one(session, args.base_url + route, warm_body, semaphore, i)
            for i in range(concurrency)
        ]
    )
    snapshots = []
    done = asyncio.Event()

    async def monitor():
        # One worker RPC per second; all modes use the same monitor protocol.
        # Skip the idle input-batch state left by the just-completed warmup.
        await asyncio.sleep(0.5)
        while not done.is_set():
            begin = time.perf_counter()
            state = await get_json(
                session, args.base_url + "/v1/kv-cache/mixed-config?runtime=true"
            )
            snapshots.append({"elapsed_seconds": begin - started, "state": state})
            with suppress(TimeoutError):
                await asyncio.wait_for(done.wait(), timeout=1)

    started = time.perf_counter()
    monitor_task = asyncio.create_task(monitor())
    try:
        results = await asyncio.gather(
            *[
                request_one(session, args.base_url + route, body, semaphore, i)
                for i in range(args.num_requests)
            ]
        )
    finally:
        done.set()
        await monitor_task
    seconds = time.perf_counter() - started
    workers = [w for row in snapshots for w in row["state"].get("workers", [])]
    peak = (
        max(workers, key=lambda w: w["active_physical_page_bytes"]) if workers else None
    )
    output = sum(r["output_tokens"] for r in results)
    result = {
        "name": name,
        "concurrency": concurrency,
        "requests": len(results),
        "wall_seconds": seconds,
        "requests_per_second": len(results) / seconds,
        "output_tokens_per_second": output / seconds,
        "output_tokens": output,
        "ttft_seconds": summarize(
            [r["ttft_seconds"] for r in results if r["ttft_seconds"] is not None]
        ),
        "tpot_seconds": summarize(
            [r["tpot_seconds"] for r in results if r["tpot_seconds"] is not None]
        ),
        "latency_seconds": summarize([r["seconds"] for r in results]),
        "peak_scheduled_cache": peak,
        "cache_snapshots": snapshots,
        "per_request": results,
    }
    print(
        f"{name} concurrency={concurrency}: "
        f"{result['output_tokens_per_second']:.2f} output tok/s; "
        f"peak active cache={peak['active_physical_page_bytes'] if peak else None}",
        flush=True,
    )
    return result


async def main_async(args):
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    seed = tokenizer.encode(
        "请客观分析以下资料中的主要信息、对象关系及细节。资料：自然场景中存在道路、建筑、人物、交通工具与植被。",
        add_special_tokens=False,
    )
    timeout = aiohttp.ClientTimeout(total=1800, sock_connect=30)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        config = await get_json(
            session, args.base_url + "/v1/kv-cache/mixed-config?runtime=true"
        )
        result = {
            "mode": config["mode"],
            "configuration": config,
            "arguments": vars(args),
            "note": (
                "Pool reservation is not cache occupancy. Scheduled physical "
                "pages include page/layer padding; payload is separate. "
                "Monitoring adds equal RPC overhead to every mode."
            ),
            "cases": [],
        }
        # Warm up the same prefill/decode kernels before timed work.
        warm = {
            "model": args.served_model,
            "prompt": (seed * 16)[:512],
            "max_tokens": 16,
            "temperature": 0,
            "ignore_eos": True,
        }
        for _ in range(2):
            async with session.post(
                args.base_url + "/v1/completions", json=warm
            ) as response:
                response.raise_for_status()
                await response.read()
        for length in args.prompt_lengths:
            prompt = (seed * (length // len(seed) + 1))[:length]
            for concurrency in args.concurrency:
                result["cases"].append(
                    await run_case(session, args, prompt, concurrency, f"text_{length}")
                )
                Path(args.output).write_text(
                    json.dumps(result, ensure_ascii=False, indent=2) + "\n"
                )
        if args.image:
            data = base64.b64encode(Path(args.image).read_bytes()).decode()
            image_body = {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {"url": "data:image/jpeg;base64," + data},
                            },
                            {
                                "type": "text",
                                "text": "请详细描述图中的对象、位置及文字。",
                            },
                        ],
                    }
                ],
                "chat_template_kwargs": {"enable_thinking": False},
            }
            for concurrency in args.concurrency:
                result["cases"].append(
                    await run_case(
                        session, args, None, concurrency, "image", image_body
                    )
                )
                Path(args.output).write_text(
                    json.dumps(result, ensure_ascii=False, indent=2) + "\n"
                )
        result["status"] = "VALID"
        Path(args.output).write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="/home/models/Qwen3.5-9B")
    parser.add_argument("--served-model", default="qwen35-9b")
    parser.add_argument("--output", required=True)
    parser.add_argument("--num-requests", type=int, default=128)
    parser.add_argument("--prompt-lengths", type=int, nargs="+", default=[512, 4096])
    parser.add_argument("--output-len", type=int, default=128)
    parser.add_argument("--concurrency", type=int, nargs="+", default=[32, 64])
    parser.add_argument("--image")
    args = parser.parse_args()
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
