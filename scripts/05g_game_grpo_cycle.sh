#!/usr/bin/env bash
# STEP 5g — GRPO on TALES training games, then the development-game test (eval box, run it in tmux):
#   RUN=game_grpo bash scripts/05g_game_grpo_cycle.sh
# 1) start the game-step service (envs/tales_step/server.py) and build the prompts from the base model's
#    episodes on TRAINING games (results/$BASE/tales_train.jsonl, from SET=train scripts/01b_eval_tales.sh)
# 2) stop the vLLM server and train (unsloth/train_grpo.py --game-chain-steps): each move is rewarded by the
#    game score gained over it and the next moves
# 3) merge, serve the trained model, play the development games as for the base model, analyze
# 4) serve the base model again
# Set PILOT=1 to stop after 3 training steps, to see how many groups get differing rewards before a long run.
# Neither the 122 evaluation games nor GPQA are touched here. Progress: results/$RUN/cycle.log.
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RUN="${RUN:-game_grpo}"
BASE="${BASE:-base}"
CKPT="${CKPT:-$HOME/ckpt/$RUN}"
ENV="${UNSLOTH_ENV:-$HOME/unsloth-env}"
GYM_DIR="${GYM_DIR:-$HOME/Gym}"
PORT="${GAME_PORT:-11200}"
HORIZON="${HORIZON:-4}"
TRAIN_ARGS="${TRAIN_ARGS:---max-steps 120 --time-budget-min 300}"
DATA="$ROOT/data/game_grpo/train.jsonl"
mkdir -p "$ROOT/results/$RUN" "$(dirname "$DATA")"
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

if ! curl -sf -m 3 "localhost:$PORT/health" >/dev/null; then
  tmux kill-session -t step 2>/dev/null
  tmux new -d -s step "$GYM_DIR/resources_servers/tales/.venv/bin/python $ROOT/envs/tales_step/server.py --port $PORT 2>&1 | tee /tmp/tales_step.log"
  for _ in $(seq 1 30); do curl -sf -m 3 "localhost:$PORT/health" >/dev/null && break; sleep 2; done
fi
curl -sf -m 3 "localhost:$PORT/health" >/dev/null || { say "the game-step service did not start (/tmp/tales_step.log)"; exit 1; }

if [[ ! -s "$DATA" ]]; then
  say "building prompts from results/$BASE/tales_train.jsonl"
  "$ENV/bin/python" unsloth/build_game_grpo.py --rollouts "results/$BASE/tales_train.jsonl" \
    --inputs "results/$BASE/tales_train_materialized_inputs.jsonl" --url "http://127.0.0.1:$PORT" \
    --horizon "$HORIZON" --out "$DATA" > "$ROOT/results/$RUN/data.log" 2>&1 || { say "building prompts failed (results/$RUN/data.log)"; exit 1; }
fi
say "$(wc -l < "$DATA") prompts in $DATA"

if [[ ! -f "$CKPT/merged/config.json" ]]; then
  while pgrep -f "gym eval run" >/dev/null; do sleep 60; done  # an evaluation still needs the served model
  tmux kill-session -t vllm 2>/dev/null; sleep 20
  [[ "${PILOT:-0}" == "1" ]] && TRAIN_ARGS="--max-steps 3 --save-steps 1000"
  say "training: $TRAIN_ARGS"
  mkdir -p "$CKPT"
  # shellcheck disable=SC2086
  "$ENV/bin/python" unsloth/train_grpo.py --data "$DATA" --out "$CKPT" --game-chain-steps "$HORIZON" \
    --game-url "http://127.0.0.1:$PORT" --max-prompt-length 3072 --max-seq-length 6144 --chain-max-tokens 1536 \
    $TRAIN_ARGS > "$ROOT/results/$RUN/train.log" 2>&1 || say "training exited with an error (results/$RUN/train.log)"
  cp "$CKPT/rewards.jsonl" "$CKPT/train_log.json" "$ROOT/results/$RUN/" 2>/dev/null
  grep "\[signal\]" "$ROOT/results/$RUN/train.log" | tail -n 3 | tee -a "$LOG"
  if [[ "${PILOT:-0}" == "1" ]]; then say "pilot finished"; serve Qwen/Qwen3-8B; exit 0; fi
  [[ -f "$CKPT/lora/adapter_config.json" ]] || { say "no adapter was saved: serving the base model again"; serve Qwen/Qwen3-8B; exit 1; }
  CKPT="$CKPT" bash scripts/05_train_grpo.sh merge >> "$ROOT/results/$RUN/train.log" 2>&1 || { say "merge failed"; serve Qwen/Qwen3-8B; exit 1; }
  say "trained and merged: $CKPT/merged"
fi

serve "$CKPT/merged"
say "development games with $RUN: same instances and protocol as $BASE"
RUN="$RUN" SET=dev PER_GAME=4 REPEATS=3 FRAMEWORKS=textworld,textworld_express,alfworld,scienceworld \
  bash scripts/01b_eval_tales.sh > "$ROOT/results/$RUN/tales_dev_run.log" 2>&1
say "episodes: $(wc -l < "$ROOT/results/$RUN/tales_dev.jsonl" 2>/dev/null || echo 0) of 660"
RUN="$RUN" SET=dev bash scripts/02c_analyze_tales.sh >> "$ROOT/results/$RUN/tales_dev_run.log" 2>&1
say "report: results/$RUN/tales_dev_analysis/report.md"
serve Qwen/Qwen3-8B
say finished
