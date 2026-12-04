#!/usr/bin/env bash
# STEP 1 — GPQA Diamond baseline with NeMo Gym (eval box, vLLM already running on :10240).
#   RUN=base bash scripts/01_eval_gpqa.sh
#   RUN=unsloth_grpo bash scripts/01_eval_gpqa.sh   # after training (step 6)
#   PREPARE=0 ...                                   # the benchmark JSONL is already in Gym (no HF token needed)
#   EXTRA="++policy_base_url=http://localhost:10241/v1 ++head_server.port=11006" ...   # a second model, in parallel
#
# Protocol (keep it fixed for every run you compare):
#   198 questions x 8 repeats, Qwen3 thinking mode, temperature 0.6, top_p 0.95 (Qwen's recommended
#   thinking-mode sampling), up to 30k output tokens, grader = mcqa lenient_answer_colon_md ("Answer: X").
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"   # uv lives here; Gym needs it to start its servers
RUN="${RUN:-base}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
GYM_DIR="${GYM_DIR:-$HOME/Gym}"
OUT_DIR="$ROOT/results/$RUN"
MAX_OUT="${MAX_OUT:-30000}"
# The gpqa benchmark config already repeats each question 8x (198 -> 1584 rows). --num-repeats multiplies
# on top of that, so keep it at 1: passing 8 here gives 64 samples per question and an ~8x longer run.
REPEATS="${REPEATS:-1}"
mkdir -p "$OUT_DIR"

cd "$GYM_DIR"
source .venv/bin/activate

# 1a. download GPQA Diamond (gated; uses hf_token from env.yaml) and write the benchmark JSONL
[[ "${PREPARE:-1}" == "1" ]] && gym eval prepare --benchmark gpqa

# 1b. start Gym's servers (agent + mcqa resources server + vllm_model proxy) and collect rollouts
gym eval run \
  --benchmark gpqa --split benchmark \
  --model-type vllm_model \
  --num-repeats "$REPEATS" \
  --temperature 0.6 --top-p 0.95 --max-output-tokens "$MAX_OUT" \
  --concurrency 64 \
  --output "$OUT_DIR/gpqa.jsonl" \
  ${EXTRA:-}

# 1c. per-task reward profile (pass rate, variance) — BLADE reads this too
gym eval profile \
  --inputs "$OUT_DIR/gpqa_materialized_inputs.jsonl" \
  --rollouts "$OUT_DIR/gpqa.jsonl"

echo
echo "Artifacts in $OUT_DIR:"
ls -1 "$OUT_DIR"
