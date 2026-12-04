#!/usr/bin/env bash
# Brev startup script (runs once at boot via `brev create -s @brev/startup_common.sh`).
# Keeps to OS-level prerequisites; the project setup runs later as your user (setup_eval_box.sh).
set -euxo pipefail
export DEBIAN_FRONTEND=noninteractive
apt-get update -y || sudo apt-get update -y
(apt-get install -y git git-lfs jq tmux htop rsync curl || sudo apt-get install -y git git-lfs jq tmux htop rsync curl)
nvidia-smi || true
