#!/usr/bin/env bash
# STEP 5m — one unattended train-and-measure cycle on the Lab Escape + Reasoning Gym mix (run it in tmux):
#   bash scripts/05m_mix_grpo_cycle.sh
# 1) wait for the base model's Reasoning Gym run (step 1c) and Lab Escape run (step 4c, MODE=eval) to finish
# 2) stop the vLLM server, train with Unsloth GRPO (step 5), merge the adapter
# 3) serve the trained model and repeat both evaluations with the same items, games and protocol
# 4) GPQA Diamond with the trained model (set GPQA=0 to skip), then serve the base model again
# Progress goes to results/$RUN/cycle.log. Each stage is skipped if its output is already complete.
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RUN="${RUN:-unsloth_grpo}"
BASE="${BASE:-base}"
CKPT="${CKPT:-$HOME/ckpt/$RUN}"
TRAIN_ARGS="${TRAIN_ARGS:---max-steps 60 --time-budget-min 150}"
mkdir -p "$ROOT/results/$RUN"
LOG="$ROOT/results/$RUN/cycle.log"
say() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$LOG"; }
lines() { [[ -f "$1" ]] && wc -l < "$1" || echo 0; }
wait_for_server() { for _ in $(seq 1 240); do curl -sf -m 3 localhost:10240/v1/models >/dev/null && return 0; sleep 5; done; return 1; }
serve() {  # serve <model path or name>
  tmux kill-session -t vllm 2>/dev/null; sleep 15
  tmux new -d -s vllm "MODEL=$1 bash $ROOT/scripts/00_serve_qwen3_8b.sh 2>&1 | tee /tmp/vllm_$RUN.log"
  wait_for_server || { say "vLLM did not come up for $1"; exit 1; }
  say "serving $1"
}
cd "$ROOT"

say "waiting for the base runs: Reasoning Gym $(lines results/$BASE/rg.jsonl)/3000, Lab Escape $(lines results/$BASE/lab_eval.jsonl)/240"
while [[ "$(lines results/$BASE/rg.jsonl)" -lt 3000 || "$(lines results/$BASE/lab_eval.jsonl)" -lt 240 ]] \
      || pgrep -f "gym eval run" >/dev/null; do sleep 60; done
RUN="$BASE" bash scripts/02d_analyze_reasoning_gym.sh >/dev/null 2>&1
say "base runs complete"

if [[ ! -f "$CKPT/merged/config.json" ]]; then
  tmux kill-session -t vllm 2>/dev/null; sleep 20
  say "training: $TRAIN_ARGS"
  # shellcheck disable=SC2086
  CKPT="$CKPT" bash scripts/05_train_grpo.sh train $TRAIN_ARGS > "$ROOT/results/$RUN/train.log" 2>&1 \
    || say "training exited with an error (see results/$RUN/train.log)"
  [[ -f "$CKPT/lora/adapter_config.json" ]] || { say "no adapter was saved: stopping, serving the base model again"; serve Qwen/Qwen3-8B; exit 1; }
  cp "$CKPT/rewards.jsonl" "$CKPT/train_log.json" "$ROOT/results/$RUN/" 2>/dev/null
  CKPT="$CKPT" bash scripts/05_train_grpo.sh merge >> "$ROOT/results/$RUN/train.log" 2>&1 || { say "merge failed"; serve Qwen/Qwen3-8B; exit 1; }
  say "trained and merged: $CKPT/merged"
fi

serve "$CKPT/merged"
say "evaluating $RUN: Reasoning Gym and Lab Escape, same protocol as $BASE"
( RUN="$RUN" GYM_UP_LOG=/tmp/gym_env_start_lab.log BASE="$BASE" MODE=eval HEAD_PORT=11004 CONCURRENCY=24 \
    bash scripts/04c_lab_escape.sh > "$ROOT/results/$RUN/lab_eval_run.log" 2>&1; say "Lab Escape done: results/$RUN/lab_eval_report.md" ) &
RUN="$RUN" bash scripts/01c_eval_reasoning_gym.sh > "$ROOT/results/$RUN/rg_run.log" 2>&1
RUN="$RUN" BASE="$BASE" bash scripts/02d_analyze_reasoning_gym.sh >> "$ROOT/results/$RUN/rg_run.log" 2>&1
say "Reasoning Gym done: results/$RUN/rg_compare_vs_$BASE.md"
wait

if [[ "${GPQA:-1}" == "1" ]]; then
  say "GPQA Diamond with $RUN"
  RUN="$RUN" bash scripts/01_eval_gpqa.sh > "$ROOT/results/$RUN/gpqa_run.log" 2>&1
  RUN="$RUN" bash scripts/02b_analyze.sh >> "$ROOT/results/$RUN/gpqa_run.log" 2>&1
  CANDIDATE="$RUN" BASE="$BASE" bash scripts/06_compare.sh >> "$ROOT/results/$RUN/gpqa_run.log" 2>&1
  say "GPQA done: results/$RUN/compare_vs_$BASE.md"
fi
serve Qwen/Qwen3-8B
say "cycle finished"
