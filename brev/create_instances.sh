#!/usr/bin/env bash
# Create the Brev instance described in brev/SPEC.md.
# Prereqs: brev CLI installed and logged in (`brev login`, or `brev login --token ...` on headless machines).
#
#   bash brev/create_instances.sh preview   # list matching instance types, create nothing
#   bash brev/create_instances.sh eval      # the 1 x H100 80GB box that runs every step
#   bash brev/create_instances.sh sync <instance-name>   # copy this repo to ~/gpqa2grpo on the instance
set -euo pipefail

EVAL_NAME="${EVAL_NAME:-gpqa-eval}"
REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"

case "${1:-preview}" in
  preview)
    echo "== candidates for ${EVAL_NAME} (1 x 80GB H100) =="
    brev search --gpu-name H100 --min-vram 80 --min-disk 300 --sort price | head -15
    ;;
  eval)
    # Optional: pin an exact type from `preview`, e.g. EVAL_TYPE=<type>; otherwise filters choose the cheapest match.
    if [[ -n "${EVAL_TYPE:-}" ]]; then
      brev create "${EVAL_NAME}" --type "${EVAL_TYPE}" -s @"${REPO_DIR}/brev/startup_common.sh"
    else
      brev create "${EVAL_NAME}" --gpu-name H100 --min-vram 80 --min-disk 300 --sort price \
        -s @"${REPO_DIR}/brev/startup_common.sh"
    fi
    ;;
  sync)
    target="${2:?usage: sync <instance-name>}"
    brev refresh   # makes the instance reachable as an ssh host alias
    rsync -az --exclude '.git' --exclude 'results' "${REPO_DIR}/" "${target}:~/gpqa2grpo/"
    echo "synced to ${target}:~/gpqa2grpo  (connect with: brev shell ${target})"
    ;;
  *)
    echo "unknown command: $1" >&2; exit 1 ;;
esac
