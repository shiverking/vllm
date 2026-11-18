#!/usr/bin/env bash
set -euo pipefail

MODE="${1:-balanced}"
if [[ $# -gt 0 ]]; then shift; fi
case "$MODE" in
  off|gentle|balanced|aggressive) ;;
  *) echo "mode must be off, gentle, balanced, or aggressive" >&2; exit 2 ;;
esac
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$PROJECT_ROOT"
export VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"
exec "$PROJECT_ROOT/.venv/bin/python" -m vllm.entrypoints.openai.api_server \
  --model /home/models/Qwen3.5-9B --served-model-name qwen35-9b \
  --host 127.0.0.1 --port 8000 --dtype bfloat16 \
  --kv-cache-mixed-mode "$MODE" --attention-backend TRITON_ATTN \
  --mm-encoder-attn-backend TORCH_SDPA --gdn-prefill-backend triton \
  --mamba-cache-dtype bfloat16 \
  --mamba-ssm-cache-dtype float32 --max-model-len 8192 \
  --max-num-seqs 64 --max-num-batched-tokens 6144 \
  --gpu-memory-utilization 0.88 --enforce-eager --no-enable-log-requests "$@"
