#!/usr/bin/env bash
# STEP 1c (report) — per-task scores for a Reasoning Gym run. Works on a partial run too.
#   RUN=base bash scripts/02d_analyze_reasoning_gym.sh
#   RUN=unsloth_grpo BASE=base bash scripts/02d_analyze_reasoning_gym.sh   # also writes rg_compare_vs_base.md
set -euo pipefail
RUN="${RUN:-base}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
D="$ROOT/results/$RUN"
args=(--rollouts "$D/rg.jsonl" --inputs "$D/rg_inputs.jsonl" --title "Qwen3-8B $RUN" --max-output-tokens "${MAX_OUT:-12288}" --out "$D/rg_analysis")
if [[ -n "${BASE:-}" && "$BASE" != "$RUN" ]]; then
  args+=(--base "$ROOT/results/$BASE/rg_analysis" --compare-out "$D/rg_compare_vs_$BASE.md")
fi
python3 "$ROOT/analysis/analyze_rg.py" "${args[@]}"
