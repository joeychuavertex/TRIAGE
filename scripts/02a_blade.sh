#!/usr/bin/env bash
# STEP 2a — BLADE (NeMo Gym's Benchmark Level Analysis and Diagnostics Engine).
#
# BLADE is an *agent skill*: a coding agent (Claude Code, Codex CLI) reads the rollouts and writes an
# evidence-backed report. This script builds the BLADE package BLADE expects, then validates it:
#   D1 skill      benchmarks/gpqa/skill/SKILL.md          (ours: analysis/blade/SKILL.md)
#   D2 rollouts   benchmarks/gpqa/rollouts/*.jsonl         (>= 2 comparable scored runs)
#   D3 golden     benchmarks/gpqa/golden_reports/          (agent-written report + metrics + anchor facts)
#
#   bash scripts/02a_blade.sh package    # after step 1 (and the optional no-think run below)
#   # -> open Claude Code / Codex in ~/Gym and paste analysis/blade/agent_prompt.md
#   bash scripts/02a_blade.sh validate   # after the agent wrote the golden report
#
# TALES (step 1b) uses the same three deliverables under benchmarks/tales/:
#   BENCH=tales bash scripts/02a_blade.sh package    # then paste analysis/blade/tales_agent_prompt.md
#   BENCH=tales bash scripts/02a_blade.sh validate   # results land in results/base/blade_tales/
#
# The second comparable run: same model with thinking disabled. It is cheap (short answers) and it tells
# you how much of the score the reasoning chain is buying, which matters for step 3.
#   RUN=base_nothink EXTRA="++policy_model.responses_api_models.vllm_model.extra_body.chat_template_kwargs.enable_thinking=false" \
#     MAX_OUT=4096 bash scripts/01_eval_gpqa.sh
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"   # uv lives here; Gym needs it to start its servers
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
GYM_DIR="${GYM_DIR:-$HOME/Gym}"
BENCH="${BENCH:-gpqa}"                      # gpqa | tales
B="$GYM_DIR/benchmarks/$BENCH"
if [[ "$BENCH" == tales ]]; then
  SKILL_SRC="$ROOT/analysis/blade/TALES_SKILL.md"; PROMPT="analysis/blade/tales_agent_prompt.md"
  ANALYSIS_DIR=tales_analysis; BLADE_OUT="$ROOT/results/base/blade_tales"
else
  SKILL_SRC="$ROOT/analysis/blade/SKILL.md"; PROMPT="analysis/blade/agent_prompt.md"
  ANALYSIS_DIR=analysis; BLADE_OUT="$ROOT/results/base/blade"
fi
TOOL="$GYM_DIR/.agents/skills/nemo-gym-blade-analysis/scripts/blade_toolkit.py"

case "${1:-package}" in
  package)
    mkdir -p "$B/skill" "$B/rollouts/sidecars" "$B/golden_reports"
    cp "$SKILL_SRC" "$B/skill/SKILL.md"
    for pair in "base:qwen3_8b_think" "base_nothink:qwen3_8b_nothink"; do
      run="${pair%%:*}"; name="${pair##*:}"
      src="$ROOT/results/$run"
      [[ -f "$src/$BENCH.jsonl" ]] || { echo "missing $src/$BENCH.jsonl (run step 1 for RUN=$run)"; continue; }
      cp "$src/$BENCH.jsonl" "$B/rollouts/$name.jsonl"
      for side in "$src"/${BENCH}_*.json "$src"/${BENCH}_*.jsonl; do
        # sidecars live one level down so BLADE's validator only counts real rollout files
        [[ -e "$side" ]] && cp "$side" "$B/rollouts/sidecars/${name}_$(basename "$side" | sed "s/^${BENCH}_//")"
      done
      rm -rf "$B/rollouts/sidecars/analysis_${name#qwen3_8b_}"
      [[ -d "$src/$ANALYSIS_DIR" ]] && cp -r "$src/$ANALYSIS_DIR" "$B/rollouts/sidecars/analysis_${name#qwen3_8b_}"
    done
    echo "BLADE package staged in $B. Next: open your agent in $GYM_DIR and paste $PROMPT"
    ;;
  validate)
    cd "$GYM_DIR" && source .venv/bin/activate
    G="$B/golden_reports/qwen3_8b_think_golden_report.md"
    uv run python "$TOOL" extract-anchor-facts --golden "$G" --benchmark "$BENCH" --model-name qwen3_8b_think \
      --output "$B/golden_reports/qwen3_8b_think_anchor_facts.json"
    uv run python "$TOOL" make-shallow --input "$G" --output "$B/golden_reports/qwen3_8b_think_shallow.md"
    uv run python "$TOOL" validate --benchmark-dir "$B" --phase all
    uv run python "$TOOL" calibrate --golden-report "$G" \
      --anchor-facts "$B/golden_reports/qwen3_8b_think_anchor_facts.json" \
      --shallow-report "$B/golden_reports/qwen3_8b_think_shallow.md"
    mkdir -p "$BLADE_OUT" && cp "$B/golden_reports/"* "$BLADE_OUT/"
    ;;
  *) echo "usage: $0 package|validate" >&2; exit 1 ;;
esac
