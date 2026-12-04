#!/usr/bin/env bash
# STEP 6 — close the loop: after re-running GPQA Diamond with the SAME protocol, compare with the base run.
#   MODEL=~/ckpt/<run>/merged bash scripts/00_serve_qwen3_8b.sh        # in tmux
#   RUN=<run> bash scripts/01_eval_gpqa.sh
#   RUN=<run> bash scripts/02b_analyze.sh
#   CANDIDATE=<run> bash scripts/06_compare.sh
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"   # uv lives here; Gym needs it to start its servers
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BASE="${BASE:-base}"; CAND="${CANDIDATE:?set CANDIDATE=<run name>}"
GYM_DIR="${GYM_DIR:-$HOME/Gym}"
cd "$GYM_DIR" && source .venv/bin/activate
# Gym's own comparison: per-metric deltas with Welch confidence intervals + per-task flips
gym eval compare \
  --baseline "$ROOT/results/$BASE/gpqa.jsonl" \
  --candidates "$ROOT/results/$CAND/gpqa.jsonl" \
  --output-dir "$ROOT/results/$CAND/gym_compare_vs_$BASE" || echo "(gym eval compare failed; see its message)"
# Our label-level diff: did the failure classes we targeted actually shrink?
python3 "$ROOT/analysis/compare_runs.py" \
  --base "$ROOT/results/$BASE/analysis" --candidate "$ROOT/results/$CAND/analysis" \
  --out "$ROOT/results/$CAND/compare_vs_$BASE.md"
