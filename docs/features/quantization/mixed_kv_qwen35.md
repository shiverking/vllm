# Qwen3.5-9B fixed mixed KV profiles

The cloud-drive branch exposes three fixed K/V cache precision profiles for the
BF16 Qwen3.5-9B hybrid decoder. They use zero-based decoder layer IDs. Every
unlisted full-attention branch remains BF16.

| Mode | Chinese label | INT8 branches |
| --- | --- | --- |
| `gentle` | 缓和 | 27K, 31K, 31V |
| `balanced` | 均衡 | 23V, 27K, 31K, 31V |
| `aggressive` | 激进 | 23K, 23V, 27K, 27V, 31K, 31V |
| `off` | BF16 baseline | None |

When `--kv-cache-mixed-mode` is omitted, this model defaults to `balanced` if
`--kv-cache-dtype` is `auto` or `bfloat16`. Other model geometries keep their
existing cache behavior. Explicit profiles reject incompatible model geometry,
non-BF16 model dtype, conflicting global cache dtype, incompatible GDN state
dtypes, and non-Triton attention backends.

Start the default balanced service:

```bash
vllm serve /home/models/Qwen3.5-9B \
  --dtype bfloat16 \
  --kv-cache-mixed-mode balanced \
  --attention-backend TRITON_ATTN
```

Select a profile through the Python engine API:

```python
from vllm import LLM

llm = LLM(
    model="/home/models/Qwen3.5-9B",
    dtype="bfloat16",
    kv_cache_mixed_mode="gentle",
)
```

The selected profile fixes the engine's cache layout at startup. Change the mode
by restarting the engine; it cannot be changed in a generation request while
cached sequences are alive. Prefix caching and the cloud-drive short-request
interface continue to use the chosen engine profile.

Use `--kv-cache-mixed-mode off --kv-cache-dtype bfloat16` for a BF16 control run.
For same-backend comparisons also specify `--attention-backend TRITON_ATTN
--mamba-cache-dtype bfloat16 --mamba-ssm-cache-dtype float32` on the baseline.
All active profiles use BF16 GDN convolution state and FP32 recurrent state.

The hybrid allocator retains compact cache storage by putting different token
counts in a common physical page. For TP1 with prefix caching disabled, BF16
layers use 528 tokens per page, one-branch INT8 layers use 704, and both-branch
INT8 layers use 1,056. A physical page is 2,196,480 bytes including dynamic FP32
scales and small alignment padding. Prefix-caching modes derive the smallest
compatible page from the existing GDN checkpoint interval: the default 528-token
GDN interval uses the same 528/704/1,056 layout; a 1,024-token GDN interval uses
768/1,024/1,536 and a 3,194,880-byte page. GDN state precision and its snapshot interval
are preserved; GDN `none` mode still allocates one state page per sequence.
Each profile uses one layer per cache group, avoiding synthetic padding layers.
The `off` mode keeps the upstream allocator unchanged.

Normally omit `--block-size` and allow profile alignment to be derived. Explicit
mixed-profile block sizes must be multiples of 48 with prefix caching disabled
(528 or larger for TP1). With prefix caching, the BF16 block size B must also
satisfy M dividing 4B for each GDN checkpoint interval M. Compatible choices
are derived automatically; invalid explicit choices produce an error instead
of silently allocating every INT8 token as a BF16 slot. Actual allocated memory
depends on sequence length, concurrency, GDN state and partially filled pages;
report it separately from ideal INT8 payload savings.

Native INT8 storage uses the Triton per-token/per-head quantizer. This differs
from the earlier G128 Q/DQ sensitivity experiment in scale grouping, rounding,
and prefill/current-token handling; its measured quality and memory behavior
must be evaluated independently. The profiles choose layers and branch
precision; quantization scales are still computed from each token/head.
