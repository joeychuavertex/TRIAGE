#!/usr/bin/env bash
# STEP 1d — GPQA development set with NeMo Gym (eval box, vLLM already running on :10240).
#   RUN=base bash scripts/01d_eval_gpqa_dev.sh
#   RUN=<trained> bash scripts/01d_eval_gpqa_dev.sh && python3 analysis/compare_mcq.py --base results/base/gpqa_dev.jsonl --candidate results/<trained>/gpqa_dev.jsonl
#
# The development set is the 348 questions of GPQA's extended set that are NOT in GPQA Diamond
# (data/gpqa_dev/gpqa_dev_benchmark.jsonl; built on a machine with Hugging Face access to the gated dataset
# and copied here). Use it to decide whether a training run helped; run GPQA Diamond (step 1) only once, on
# the model already chosen, so Diamond stays a test set.
# These questions are the ones GPQA's authors left out of Diamond, so they are somewhat noisier and easier:
# compare models on them, do not read the level as a Diamond score.
#
# Protocol: as step 1 (thinking mode, temperature 0.6, top_p 0.95, up to 30k output tokens, the same prompt
# and grader), 348 questions x 4 repeats = 1,392 rollouts.
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
RUN="${RUN:-base}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
GYM_DIR="${GYM_DIR:-$HOME/Gym}"
OUT_DIR="$ROOT/results/$RUN"
SRC="$ROOT/data/gpqa_dev/gpqa_dev_benchmark.jsonl"
B="$GYM_DIR/benchmarks/gpqa_dev"
[[ -s "$SRC" ]] || { echo "missing $SRC" >&2; exit 1; }
mkdir -p "$OUT_DIR" "$B/data"

# a second benchmark next to Gym's gpqa: same servers, prompt and grader, other questions, 4 repeats
cp "$SRC" "$B/data/gpqa_dev_benchmark.jsonl"
cp "$GYM_DIR/benchmarks/gpqa/__init__.py" "$B/" 2>/dev/null || : > "$B/__init__.py"
for f in config.yaml manifest.yaml; do
  sed -e 's/gpqa_mcqa_/gpqa_dev_mcqa_/g' -e 's/name: gpqa$/name: gpqa_dev/' \
      -e 's#benchmarks/gpqa/data/gpqa_diamond_benchmark.jsonl#benchmarks/gpqa_dev/data/gpqa_dev_benchmark.jsonl#' \
      -e 's/num_repeats: 8/num_repeats: 4/' -e 's#benchmarks/gpqa/prepare.py#benchmarks/gpqa_dev/prepare.py#' "$GYM_DIR/benchmarks/gpqa/$f" > "$B/$f"
done
# Gym requires a prepare script for a benchmark dataset; the questions are already in place, so it only checks
cat > "$B/prepare.py" <<'PY'
from pathlib import Path

OUTPUT_FPATH = Path(__file__).parent / "data" / "gpqa_dev_benchmark.jsonl"


def prepare() -> Path:
    if not OUTPUT_FPATH.exists():
        raise FileNotFoundError(f"{OUTPUT_FPATH}: run scripts/01d_eval_gpqa_dev.sh, which copies it")
    return OUTPUT_FPATH


if __name__ == "__main__":
    prepare()
PY

cd "$GYM_DIR"
source .venv/bin/activate
gym eval run \
  --benchmark gpqa_dev --split benchmark \
  --model-type vllm_model \
  --num-repeats 1 \
  --temperature 0.6 --top-p 0.95 --max-output-tokens "${MAX_OUT:-30000}" \
  --concurrency 64 \
  --output "$OUT_DIR/gpqa_dev.jsonl" \
  ${EXTRA:-}
echo "rollouts: $(wc -l < "$OUT_DIR/gpqa_dev.jsonl")"
