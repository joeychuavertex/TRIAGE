#!/usr/bin/env bash
# One-time setup on the GPU box (run as your user, from the repository root):
#   export HF_TOKEN=hf_...   # accept the GPQA terms first: https://huggingface.co/datasets/Idavidrein/gpqa
#   bash brev/setup_eval_box.sh
set -euo pipefail
: "${HF_TOKEN:?export HF_TOKEN first (GPQA is gated)}"

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
GYM_DIR="${GYM_DIR:-$HOME/Gym}"
GYM_REF="${GYM_REF:-v0.7.0}"

# 1) uv
if ! command -v uv >/dev/null; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

# 2) NeMo Gym, pinned (Python 3.13.14 is required by Gym)
if [[ ! -d "$GYM_DIR" ]]; then
  git clone --branch "$GYM_REF" --depth 1 https://github.com/NVIDIA-NeMo/Gym.git "$GYM_DIR"
fi
cd "$GYM_DIR"
uv venv --python 3.13.14 --allow-existing .venv
source .venv/bin/activate
uv sync --locked --extra dev

# 3) our custom environments go next to the built-in ones
for env in chain_and_choose lab_escape; do
  rm -rf "resources_servers/$env"
  cp -r "$ROOT/envs/$env" "resources_servers/$env"
done

# 4) vLLM in its own venv (Python 3.12) so it does not fight Gym's dependencies
deactivate || true
uv venv --python 3.12 --allow-existing "$HOME/vllm-env"
source "$HOME/vllm-env/bin/activate"
uv pip install "vllm>=0.12.0" "huggingface_hub[cli]" pycountry torchvision   # vllm 0.34 needs both at startup but does not pull them in
hf download Qwen/Qwen3-8B
deactivate

# 5) Java runtime for TALES (step 1b): TextWorld Express and ScienceWorld start a Java gateway
if ! command -v java >/dev/null; then
  sudo DEBIAN_FRONTEND=noninteractive apt-get update -qq
  sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq default-jre-headless
fi

# 6) env.yaml for Gym: where the policy model lives (scripts/00_serve_qwen3_8b.sh serves it on :10240)
sed "s|__HF_TOKEN__|${HF_TOKEN}|" "$ROOT/configs/env.yaml.example" > "$GYM_DIR/env.yaml"
echo "Eval box ready. Gym: $GYM_DIR ($GYM_REF), vLLM venv: ~/vllm-env"
