#!/usr/bin/env bash
# STEP 4a — our custom NeMo Gym environment, Chain-and-Choose (eval box, vLLM on :10240).
#   RUN=base bash scripts/04a_chain_and_choose.sh
# 1) unit tests (verifier fixture + generator invariants)
# 2) generate train/validation/example data sized by the step-3 plan
# 3) collect base-model rollouts on a probe set, so we can check the difficulty is in GRPO's useful band
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"   # uv lives here; Gym needs it to start its servers
RUN="${RUN:-base}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
GYM_DIR="${GYM_DIR:-$HOME/Gym}"
PLAN="$ROOT/results/$RUN/plan/plan.json"
DATA="$ROOT/data/gpqa_targeted"
ENV_DIR="$GYM_DIR/resources_servers/chain_and_choose"
mkdir -p "$DATA"

rows=$(python3 -c "import json;print(json.load(open('$PLAN'))['chain_and_choose']['rows'])")
min_s=$(python3 -c "import json;print(json.load(open('$PLAN'))['chain_and_choose']['min_steps'])")
max_s=$(python3 -c "import json;print(json.load(open('$PLAN'))['chain_and_choose']['max_steps'])")

# keep Gym's copy in sync with this repo
rm -rf "$ENV_DIR" && cp -r "$ROOT/envs/chain_and_choose" "$ENV_DIR"

cd "$GYM_DIR" && source .venv/bin/activate
gym env test --resources-server chain_and_choose

G="$ENV_DIR/generator.py"
python "$G" --size "$rows" --seed 1 --min-steps "$min_s" --max-steps "$max_s" --output "$DATA/chain_train.jsonl"
python "$G" --size 300 --seed 2 --min-steps "$min_s" --max-steps "$max_s" --output "$DATA/chain_val.jsonl"
python "$G" --size 5 --seed 3 --output "$ENV_DIR/data/example.jsonl"
python "$G" --size 240 --seed 4 --min-steps 2 --max-steps 6 --output "$DATA/chain_probe.jsonl"

# Difficulty probe with the base policy: same sampling as GPQA, but a training-sized budget.
# shellcheck source=scripts/_gym_serve.sh
source "$ROOT/scripts/_gym_serve.sh"
gym_up --resources-server chain_and_choose --model-type vllm_model
trap gym_down EXIT
gym eval run --no-serve \
  --agent chain_and_choose_simple_agent \
  --input "$DATA/chain_probe.jsonl" \
  --num-repeats 4 \
  --temperature 0.6 --top-p 0.95 --max-output-tokens 12288 \
  --concurrency 64 \
  --output "$ROOT/results/$RUN/chain_probe.jsonl"

python3 "$ROOT/analysis/game_report.py" --rollouts "$ROOT/results/$RUN/chain_probe.jsonl" \
  --out "$ROOT/results/$RUN/chain_probe_report.md"
