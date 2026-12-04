#!/usr/bin/env bash
# STEP 4c — our second custom NeMo Gym environment, Lab Escape (eval box, vLLM on :10240).
#   RUN=base bash scripts/04c_lab_escape.sh                    # everything below
#   RUN=unsloth_grpo MODE=eval bash scripts/04c_lab_escape.sh  # after training: step 2 only, compared with BASE
#   RUN=base MODE=train_play TRAIN_GAMES=300 ...               # only step 3: the model's own training-game episodes
#   HEAD_PORT=11004 CONCURRENCY=24 MODE=eval ...               # next to another `gym eval run`: own head-server
#                                                              #   port, and leave it most of vLLM's 64 slots
#
# 1) unit tests, and the solver proves a range of games solvable
# 2) held-out games, whole episodes: first-try accuracy, correction rate after feedback, slip counts
# 3) training games, whole episodes, once: the game states the model itself gets into
# 4) one-decision rows for GRPO (train / validation), half of the train states taken from 3)
# 5) one-decision probe: are the rows in GRPO's useful band (reward variance across repeats)?
# 6) join with the Chain-and-Choose and Reasoning Gym rows, if steps 4a and 4b have written them
#
# Game seeds never overlap: 9 = held-out episodes, 5 = training episodes, 1 = train rows, 2 = validation
# rows, 3 = probe rows (see envs/lab_escape/generator.py).
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"   # uv lives here; Gym needs it to start its servers
RUN="${RUN:-base}"
BASE="${BASE:-base}"
MODE="${MODE:-all}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
GYM_DIR="${GYM_DIR:-$HOME/Gym}"
DATA="$ROOT/data/gpqa_targeted"
OUT="$ROOT/results/$RUN"
ENV_DIR="$GYM_DIR/resources_servers/lab_escape"
LAB_ROWS="${LAB_ROWS:-3000}"
CONCURRENCY="${CONCURRENCY:-64}"
HEAD_PORT="${HEAD_PORT:-}"
PORT_ARG=()
[[ -n "$HEAD_PORT" ]] && PORT_ARG=("++head_server.port=$HEAD_PORT")
DOORS="${DOORS:-1,2}"                  # held-out and training episodes; one-decision rows use every knob's default
mkdir -p "$DATA" "$OUT"

# keep Gym's copy in sync with this repo
rm -rf "$ENV_DIR" && cp -r "$ROOT/envs/lab_escape" "$ENV_DIR"
cd "$GYM_DIR" && source .venv/bin/activate
G="$ENV_DIR/generator.py"

if [[ "$MODE" == "all" ]]; then
  gym env test --resources-server lab_escape
  python "$ENV_DIR/solver.py" --seeds 0-499 --doors 2 --steps 4 --spread 3 --distractors 3
fi

python "$G" episodes --size 60 --seed 9 --doors "$DOORS" --output "$DATA/lab_eval_episodes.jsonl"

# shellcheck source=scripts/_gym_serve.sh
source "$ROOT/scripts/_gym_serve.sh"
if [[ -n "$HEAD_PORT" ]]; then
  gym_up_on_port "$HEAD_PORT" --resources-server lab_escape --model-type vllm_model
else
  gym_up --resources-server lab_escape --model-type vllm_model
fi
trap gym_down EXIT

play() {   # play <input rows> <repeats> <output rollouts>
  gym eval run --no-serve --resume --agent lab_escape_gymnasium_agent \
    --input "$1" --num-repeats "$2" \
    --temperature 0.6 --top-p 0.95 --max-output-tokens 4096 \
    --concurrency "$CONCURRENCY" --output "$3" "${PORT_ARG[@]}"
}

if [[ "$MODE" == "train_play" ]]; then   # only 3): the model's own episodes on training games (seed 5)
  python "$G" episodes --size "${TRAIN_GAMES:-150}" --seed 5 --doors "$DOORS" --output "$DATA/lab_train_episodes.jsonl"
  play "$DATA/lab_train_episodes.jsonl" "${TRAIN_PLAYS:-1}" "$OUT/lab_train_play.jsonl"
  exit 0
fi

# 2) held-out games: the before/after measure. Same sampling and step budget as TALES.
play "$DATA/lab_eval_episodes.jsonl" 4 "$OUT/lab_eval.jsonl"
baseline=()
if [[ "$RUN" != "$BASE" && -f "$ROOT/results/$BASE/lab_eval.jsonl" ]]; then
  baseline=(--baseline "$ROOT/results/$BASE/lab_eval.jsonl")
fi
python3 "$ROOT/analysis/lab_escape_report.py" --rollouts "$OUT/lab_eval.jsonl" "${baseline[@]}" \
  --out "$OUT/lab_eval_report.md"
[[ "$MODE" == "eval" ]] && exit 0

# 3) training games, played once each
python "$G" episodes --size 150 --seed 5 --doors "$DOORS" --output "$DATA/lab_train_episodes.jsonl"
play "$DATA/lab_train_episodes.jsonl" 1 "$OUT/lab_train_play.jsonl"

# 4) one-decision rows
python "$G" decisions --size "$LAB_ROWS" --seed 1 --rollouts "$OUT/lab_train_play.jsonl" --output "$DATA/lab_train.jsonl"
python "$G" decisions --size 300 --seed 2 --output "$DATA/lab_val.jsonl"
python "$G" decisions --size 240 --seed 3 --output "$DATA/lab_probe.jsonl"
python "$G" episodes --size 5 --seed 3 --output "$ENV_DIR/data/example.jsonl"
python "$G" decisions --size 8 --seed 3 --output "$ENV_DIR/data/example_decisions.jsonl"

# 5) difficulty probe with the base policy, at a training-sized budget
gym eval run --no-serve --agent lab_escape_simple_agent \
  --input "$DATA/lab_probe.jsonl" --num-repeats 4 \
  --temperature 0.6 --top-p 0.95 --max-output-tokens 8192 \
  --concurrency "$CONCURRENCY" --output "$OUT/lab_probe.jsonl" "${PORT_ARG[@]}"
python3 "$ROOT/analysis/lab_escape_report.py" --rollouts "$OUT/lab_probe.jsonl" --out "$OUT/lab_probe_report.md"

# 6) one multi-environment GRPO dataset. Each row keeps its agent_ref, so Gym routes it to its own verifier.
mix=(--extra-train "$DATA/lab_train.jsonl" --extra-val "$DATA/lab_val.jsonl")
if [[ -f "$DATA/chain_train.jsonl" && -f "$DATA/rg_train.jsonl" ]]; then
  mix+=(--chain-train "$DATA/chain_train.jsonl" --chain-val "$DATA/chain_val.jsonl"
        --rg-train "$DATA/rg_train.jsonl" --rg-val "$DATA/rg_val.jsonl")
else
  echo "No Chain-and-Choose / Reasoning Gym rows in $DATA yet: the mix holds Lab Escape only."
  echo "Run scripts/04a_chain_and_choose.sh and scripts/04b_reasoning_gym.sh to add them (04b rebuilds the mix)."
fi
python3 "$ROOT/scripts/build_mix.py" "${mix[@]}" --out-dir "$DATA"
echo "Data ready in $DATA (train.jsonl, validation.jsonl). Reports: $OUT/lab_eval_report.md, $OUT/lab_probe_report.md"
