#!/usr/bin/env bash
# STEP 1c — Reasoning Gym baseline with NeMo Gym (eval box, vLLM already running on :10240).
#   RUN=base bash scripts/01c_eval_reasoning_gym.sh
#   RUN=unsloth_grpo bash scripts/01c_eval_reasoning_gym.sh   # after training: same items, same protocol
# Then: RUN=base bash scripts/02d_analyze_reasoning_gym.sh
#       RUN=unsloth_grpo BASE=base bash scripts/02d_analyze_reasoning_gym.sh   # adds the comparison
#
# This is an evaluation, separate from step 4b (which builds the GRPO training data). It starts its own Gym
# servers on a second head-server port, so it can run next to another `gym eval run`.
#
# Protocol (keep it fixed for every run you compare):
#   20 tasks x 50 items x 3 repeats = 3,000 rollouts, Qwen3 thinking mode, temperature 0.6, top_p 0.95,
#   up to 12,288 output tokens (the GRPO sequence budget), the same answer-format suffix as the training rows.
#   - 10 "trained" tasks: the ones step 3 can put in the GRPO mix (analysis/capability_map.py)
#   - 10 "held_out" tasks: never in the training mix; they show whether a gain transfers
#   Item seeds start at 9001. Step 4b uses 101.. (train) and 5101.. (validation), so the eval items are
#   generated from different seeds than anything the model trains on.
# The item file is written once (data/rg_eval/inputs.jsonl) and reused by every later run.
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"   # uv lives here; Gym needs it to start its servers
RUN="${RUN:-base}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
GYM_DIR="${GYM_DIR:-$HOME/Gym}"
OUT_DIR="$ROOT/results/$RUN"
EVAL_SET="${EVAL_SET:-$ROOT/data/rg_eval/inputs.jsonl}"
ITEMS="${ITEMS:-50}"
REPEATS="${REPEATS:-3}"
MAX_OUT="${MAX_OUT:-12288}"
CONCURRENCY="${CONCURRENCY:-64}"
HEAD_PORT="${HEAD_PORT:-11003}"
TRAINED_TASKS="${TRAINED_TASKS:-decimal_arithmetic power_function complex_arithmetic simple_integration polynomial_equations knights_knaves zebra_puzzles propositional_logic syllogism color_cube_rotation}"
HELD_OUT_TASKS="${HELD_OUT_TASKS:-intermediate_integration simple_equations prime_factorization bitwise_arithmetic self_reference aiw circuit_logic family_relationships number_sequence mini_sudoku}"
mkdir -p "$OUT_DIR" "$(dirname "$EVAL_SET")"

cd "$GYM_DIR"
source .venv/bin/activate

# 1c-1. start the servers (agent + reasoning_gym resources server + vllm_model proxy). The first start builds
#       the server's venv, which is also where the reasoning_gym package lives.
# shellcheck source=scripts/_gym_serve.sh
GYM_UP_LOG="${GYM_UP_LOG:-/tmp/gym_env_start_rg.log}"
source "$ROOT/scripts/_gym_serve.sh"
start_servers() {
  gym_up_on_port "$HEAD_PORT" --resources-server reasoning_gym --model-type vllm_model ${EXTRA:-}
}
start_servers
trap gym_down EXIT

# 1c-2. the fixed item file: written once, with the verifier's own reasoning_gym version
RG="$GYM_DIR/resources_servers/reasoning_gym"
RG_PY="$RG/.venv/bin/python"
if [[ ! -s "$EVAL_SET" ]]; then
  parts="$(dirname "$EVAL_SET")/parts"; mkdir -p "$parts"
  seed=9000
  for task in $TRAINED_TASKS $HELD_OUT_TASKS; do
    seed=$((seed + 1))
    "$RG_PY" "$RG/scripts/create_dataset.py" --task "$task" --size "$ITEMS" --seed "$seed" \
      --output "$parts/$task.jsonl"
  done
  "$RG_PY" - "$EVAL_SET" "$parts" "$TRAINED_TASKS" "$HELD_OUT_TASKS" <<'EOF'
import json, sys
from importlib.metadata import version
out, parts, trained, held = sys.argv[1], sys.argv[2], sys.argv[3].split(), sys.argv[4].split()
suffix = "\n\nThink step by step. Then give only your final answer inside <answer></answer> tags."  # = build_mix.py
n = 0
with open(out, "w") as f:
    for group, tasks in (("trained", trained), ("held_out", held)):
        for task in tasks:
            for line in open(f"{parts}/{task}.jsonl"):
                r = json.loads(line)
                r["responses_create_params"]["input"][-1]["content"] += suffix
                r["metadata"]["eval_group"] = group
                f.write(json.dumps(r, ensure_ascii=False) + "\n"); n += 1
json.dump({"reasoning_gym_version": version("reasoning-gym"), "items": n, "trained": trained, "held_out": held},
          open(out.replace(".jsonl", "_meta.json"), "w"), indent=2)
print(f"wrote {n} items -> {out}")
EOF
fi
cp "$EVAL_SET" "$OUT_DIR/rg_inputs.jsonl"

# 1c-3. collect rollouts. --resume keeps finished rollouts, so a stopped run can be started again.
expected=$(( $(wc -l < "$EVAL_SET") * REPEATS ))
for attempt in $(seq 1 "${MAX_ATTEMPTS:-3}"); do
  gym eval run --no-serve --resume --interleave-repeats \
    --agent reasoning_gym_simple_agent \
    --input "$OUT_DIR/rg_inputs.jsonl" \
    --num-repeats "$REPEATS" \
    --temperature 0.6 --top-p 0.95 --max-output-tokens "$MAX_OUT" \
    --concurrency "$CONCURRENCY" \
    --output "$OUT_DIR/rg.jsonl" \
    "++head_server.port=$HEAD_PORT" \
    ${EXTRA:-} || true
  have=$(wc -l < "$OUT_DIR/rg.jsonl")
  echo "attempt $attempt: $have / $expected rollouts"
  [[ "$have" -ge "$expected" ]] && break
  gym_down; start_servers
done

echo
echo "Artifacts in $OUT_DIR:"
ls -1 "$OUT_DIR" | grep '^rg'
