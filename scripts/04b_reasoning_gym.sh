#!/usr/bin/env bash
# STEP 4b — Reasoning Gym tasks through NeMo Gym's built-in reasoning_gym resources server (eval box).
#   RUN=base bash scripts/04b_reasoning_gym.sh
# Task list and per-task sizes come from the step-3 plan (results/$RUN/plan/plan.json).
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"   # uv lives here; Gym needs it to start its servers
RUN="${RUN:-base}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
GYM_DIR="${GYM_DIR:-$HOME/Gym}"
PLAN="$ROOT/results/$RUN/plan/plan.json"
DATA="$ROOT/data/gpqa_targeted"
RG="$GYM_DIR/resources_servers/reasoning_gym"
mkdir -p "$DATA/rg_parts"

cd "$GYM_DIR" && source .venv/bin/activate
# the reasoning_gym server has its own dependency set; make sure the package is importable here
python -c "import reasoning_gym" 2>/dev/null || uv pip install "reasoning-gym>=0.1.19"

python3 - "$PLAN" > "$DATA/rg_tasks.tsv" <<'EOF'
import json, sys
for task, n in json.load(open(sys.argv[1]))["reasoning_gym_tasks"].items():
    print(f"{task}\t{n}")
EOF

seed=100
: > "$DATA/rg_train.jsonl"; : > "$DATA/rg_val.jsonl"
while IFS=$'\t' read -r task n; do
  seed=$((seed + 1))
  python "$RG/scripts/create_dataset.py" --task "$task" --size "$n" --seed "$seed" \
    --output "$DATA/rg_parts/${task}_train.jsonl"
  python "$RG/scripts/create_dataset.py" --task "$task" --size 25 --seed $((seed + 5000)) \
    --output "$DATA/rg_parts/${task}_val.jsonl"
  cat "$DATA/rg_parts/${task}_train.jsonl" >> "$DATA/rg_train.jsonl"
  cat "$DATA/rg_parts/${task}_val.jsonl" >> "$DATA/rg_val.jsonl"
done < "$DATA/rg_tasks.tsv"

# Join the environments into one multi-environment GRPO dataset (each row keeps its agent_ref).
# Lab Escape rows are included when step 4c has already written them.
extra=()
if [[ -f "$DATA/lab_train.jsonl" && -f "$DATA/lab_val.jsonl" ]]; then
  extra=(--extra-train "$DATA/lab_train.jsonl" --extra-val "$DATA/lab_val.jsonl")
fi
python3 "$ROOT/scripts/build_mix.py" \
  --chain-train "$DATA/chain_train.jsonl" --chain-val "$DATA/chain_val.jsonl" \
  --rg-train "$DATA/rg_train.jsonl" --rg-val "$DATA/rg_val.jsonl" \
  "${extra[@]}" --out-dir "$DATA"

# Optional smoke test of the Reasoning Gym verifier with the base policy (20 rows x 2 repeats)
head -n 20 "$DATA/rg_val.jsonl" > "$DATA/rg_smoke.jsonl"
python3 - "$DATA/rg_smoke.jsonl" <<'EOF'
import json, sys
p = sys.argv[1]
rows = [json.loads(l) for l in open(p)]
suffix = "\n\nThink step by step. Then give only your final answer inside <answer></answer> tags."
for r in rows:
    r["responses_create_params"]["input"][-1]["content"] += suffix
open(p, "w").writelines(json.dumps(r) + "\n" for r in rows)
EOF
# shellcheck source=scripts/_gym_serve.sh
source "$ROOT/scripts/_gym_serve.sh"
gym_up --resources-server reasoning_gym --model-type vllm_model
trap gym_down EXIT
gym eval run --no-serve --agent reasoning_gym_simple_agent \
  --input "$DATA/rg_smoke.jsonl" --num-repeats 2 --temperature 0.6 --top-p 0.95 --max-output-tokens 12288 \
  --output "$ROOT/results/$RUN/rg_smoke.jsonl"
echo "Data ready in $DATA (train.jsonl, validation.jsonl). Next: bash scripts/05_train_grpo.sh data"
