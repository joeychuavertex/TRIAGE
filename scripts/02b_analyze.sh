#!/usr/bin/env bash
# STEP 2b — our deterministic failure analysis (+ domains), complements BLADE.
#   RUN=base bash scripts/02b_analyze.sh
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"   # uv lives here; Gym needs it to start its servers
RUN="${RUN:-base}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
D="$ROOT/results/$RUN"
cd "$ROOT"
if [[ ! -f analysis/gpqa_domains.csv ]]; then
  # needs `datasets` and HF_TOKEN (GPQA is gated); the Gym venv has datasets installed
  source "${GYM_DIR:-$HOME/Gym}/.venv/bin/activate"
  python analysis/fetch_gpqa_domains.py --output analysis/gpqa_domains.csv
fi
python3 analysis/analyze_gpqa.py \
  --rollouts "$D/gpqa.jsonl" \
  --inputs "$D/gpqa_materialized_inputs.jsonl" \
  --domains analysis/gpqa_domains.csv \
  --max-output-tokens "${MAX_OUT:-30000}" \
  --title "Qwen3-8B $RUN" \
  --out "$D/analysis"
