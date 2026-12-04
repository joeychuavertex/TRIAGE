#!/usr/bin/env bash
# STEP 5s — GRPO on science questions that are not GPQA, then the GPQA development set (eval box, in tmux):
#   RUN=sci_grpo bash scripts/05s_sci_grpo_cycle.sh
# 1) pre-screen data/sci_mcq/pool.jsonl (unsloth/build_sci_mcq.py) with the served base model and keep the
#    questions it gets right only some of the time (unsloth/prescreen_mcq.py)
# 2) stop the vLLM server, train on those (unsloth/train_grpo.py through step 5), merge
# 3) serve the trained model, run the GPQA development set (step 1d), compare with the base model
# 4) serve the base model again
# GPQA Diamond is not touched: run it once, on the model finally chosen. Progress: results/$RUN/cycle.log.
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RUN="${RUN:-sci_grpo}"
BASE="${BASE:-base}"
CKPT="${CKPT:-$HOME/ckpt/$RUN}"
ENV="${UNSLOTH_ENV:-$HOME/unsloth-env}"
POOL="${POOL:-$ROOT/data/sci_mcq/pool.jsonl}"
TRAIN="${TRAIN:-$ROOT/data/sci_mcq/train.jsonl}"
TRAIN_ARGS="${TRAIN_ARGS:---max-steps 100 --time-budget-min 420 --max-prompt-length 2048}"
mkdir -p "$ROOT/results/$RUN"
LOG="$ROOT/results/$RUN/cycle.log"
say() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$LOG"; }
wait_for_server() { for _ in $(seq 1 240); do curl -sf -m 3 localhost:10240/v1/models >/dev/null && return 0; sleep 5; done; return 1; }
serve() {
  tmux kill-session -t vllm 2>/dev/null; sleep 15
  tmux new -d -s vllm "MODEL=$1 bash $ROOT/scripts/00_serve_qwen3_8b.sh 2>&1 | tee /tmp/vllm_$RUN.log"
  wait_for_server || { say "vLLM did not come up for $1"; exit 1; }
  say "serving $1"
}
cd "$ROOT"
[[ -s "$POOL" ]] || { say "missing $POOL (unsloth/build_sci_mcq.py)"; exit 1; }

if [[ ! -s "$TRAIN" ]]; then
  curl -sf -m 5 localhost:10240/v1/models | grep -q '"root":"Qwen/Qwen3-8B"' || serve Qwen/Qwen3-8B
  say "pre-screening $(wc -l < "$POOL") questions with the base model"
  "$ENV/bin/python" unsloth/prescreen_mcq.py --pool "$POOL" --out "$TRAIN" > "$ROOT/results/$RUN/prescreen.log" 2>&1 \
    || { say "pre-screening failed (results/$RUN/prescreen.log)"; exit 1; }
  tail -n 1 "$ROOT/results/$RUN/prescreen.log" | tee -a "$LOG"
fi

if [[ ! -f "$CKPT/merged/config.json" ]]; then
  while pgrep -f "gym eval run" >/dev/null; do sleep 60; done
  tmux kill-session -t vllm 2>/dev/null; sleep 20
  say "training on $(wc -l < "$TRAIN") questions: $TRAIN_ARGS"
  # shellcheck disable=SC2086
  CKPT="$CKPT" TRAIN_FILE="$TRAIN" bash scripts/05_train_grpo.sh train $TRAIN_ARGS > "$ROOT/results/$RUN/train.log" 2>&1 \
    || say "training exited with an error (results/$RUN/train.log)"
  cp "$CKPT/rewards.jsonl" "$CKPT/train_log.json" "$ROOT/results/$RUN/" 2>/dev/null
  [[ -f "$CKPT/lora/adapter_config.json" ]] || { say "no adapter was saved: serving the base model again"; serve Qwen/Qwen3-8B; exit 1; }
  CKPT="$CKPT" bash scripts/05_train_grpo.sh merge >> "$ROOT/results/$RUN/train.log" 2>&1 || { say "merge failed"; serve Qwen/Qwen3-8B; exit 1; }
  say "trained and merged: $CKPT/merged"
fi

serve "$CKPT/merged"
say "GPQA development set with $RUN"
RUN="$RUN" bash scripts/01d_eval_gpqa_dev.sh > "$ROOT/results/$RUN/gpqa_dev_run.log" 2>&1
say "answers: $(wc -l < "$ROOT/results/$RUN/gpqa_dev.jsonl" 2>/dev/null || echo 0) of 1392"
python3 analysis/compare_mcq.py --base "results/$BASE/gpqa_dev.jsonl" --candidate "results/$RUN/gpqa_dev.jsonl" \
  > "$ROOT/results/$RUN/gpqa_dev_vs_$BASE.md" 2>&1
say "comparison: results/$RUN/gpqa_dev_vs_$BASE.md"
serve Qwen/Qwen3-8B
say finished
