#!/usr/bin/env bash
# STEP 1b (report) — scores and failure labels for a TALES run. Works on a partial run too.
#   RUN=base bash scripts/02c_analyze_tales.sh
#   RUN=base SET=dev bash scripts/02c_analyze_tales.sh
set -euo pipefail
RUN="${RUN:-base}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
D="$ROOT/results/$RUN"
# SET=dev reports the development games (see scripts/01b_eval_tales.sh); a game's row then averages its instances
SET="${SET:-eval}"
NAME="tales"; [[ "$SET" != "eval" ]] && NAME="tales_$SET"
python3 "$ROOT/analysis/analyze_tales.py" \
  --rollouts "$D/$NAME.jsonl" \
  --inputs "$D/${NAME}_materialized_inputs.jsonl" \
  --title "Qwen3-8B $RUN ($SET games)" \
  --out "$D/${NAME}_analysis"
