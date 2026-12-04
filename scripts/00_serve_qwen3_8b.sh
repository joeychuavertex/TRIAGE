#!/usr/bin/env bash
# Serve a policy with vLLM's OpenAI-compatible server on :10240 (eval box).
#   bash scripts/00_serve_qwen3_8b.sh                     # base model
#   MODEL=~/ckpt/<run>/merged bash scripts/00_serve_qwen3_8b.sh   # trained model (step 6)
#   MODEL=... PORT=10241 GPU_UTIL=0.45 bash scripts/00_serve_qwen3_8b.sh   # a second server on the same GPU
# Run it in tmux; it stays in the foreground.
set -euo pipefail
MODEL="${MODEL:-Qwen/Qwen3-8B}"
SERVED_NAME="${SERVED_NAME:-Qwen/Qwen3-8B}"   # keep the name stable so env.yaml never changes
source "$HOME/vllm-env/bin/activate"
exec vllm serve "$MODEL" \
  --served-model-name "$SERVED_NAME" \
  --port "${PORT:-10240}" \
  --dtype bfloat16 \
  --max-model-len 32768 \
  --max-num-seqs 64 \
  --gpu-memory-utilization "${GPU_UTIL:-0.92}" \
  --enable-prefix-caching \
  --reasoning-parser qwen3
# --reasoning-parser qwen3 splits <think>...</think> into a separate reasoning item, so
# the GPQA grader only sees the final answer text, and our analysis can read the chain separately.
