#!/usr/bin/env bash
# STEP 3 — rank capabilities by (recoverable points x RL-trainability) and write the training plan.
#   RUN=base bash scripts/03_capabilities.sh
set -euo pipefail
RUN="${RUN:-base}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
python3 "$ROOT/analysis/capability_map.py" \
  --summary "$ROOT/results/$RUN/analysis/summary.json" \
  --total-train-rows "${TRAIN_ROWS:-12000}" \
  --out "$ROOT/results/$RUN/plan"
