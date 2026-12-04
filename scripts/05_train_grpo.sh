#!/usr/bin/env bash
# STEP 5 — GRPO with Unsloth and LoRA on one GPU (the same box that serves and evaluates the model).
#   bash scripts/05_train_grpo.sh setup    # once: Python env with unsloth + vllm (no GPU needed)
#   bash scripts/05_train_grpo.sh data     # pick the prompts (no GPU needed)
#   bash scripts/05_train_grpo.sh train    # needs the whole GPU: stop the vLLM server first
#   bash scripts/05_train_grpo.sh merge    # LoRA adapter -> 16-bit model for vLLM
# Then serve it and re-run the same evaluations as for the base model:
#   MODEL=$CKPT/merged bash scripts/00_serve_qwen3_8b.sh
#   RUN=unsloth_grpo bash scripts/01c_eval_reasoning_gym.sh && RUN=unsloth_grpo BASE=base bash scripts/02d_analyze_reasoning_gym.sh
#   RUN=unsloth_grpo MODE=eval bash scripts/04c_lab_escape.sh
#
# The reward comes from NeMo Gym's verifiers over HTTP, as in Unsloth's NeMo Gym notebooks. Every row is one
# model call (an MCQ, a Reasoning Gym item, or one Lab Escape command), so nothing here is multi-turn.
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
GYM_DIR="${GYM_DIR:-$HOME/Gym}"
DATA="$ROOT/data/gpqa_targeted"
ENV="${UNSLOTH_ENV:-$HOME/unsloth-env}"
CKPT="${CKPT:-$HOME/ckpt/unsloth_grpo}"
HEAD_PORT="${HEAD_PORT:-11005}"
SIZE="${SIZE:-800}"

case "${1:-}" in
  setup)
    uv venv --python 3.12 --allow-existing "$ENV"
    # The floor on vLLM matters: without it the resolver backtracks to vllm 0.2.5, which does not build.
    # Run with: unsloth 2026.11.9, vllm 0.33.0, trl 1.15.0, transformers 5.17.0, torch 2.14.0+cu130, peft 0.22.0.
    uv pip install --python "$ENV/bin/python" unsloth "vllm>=0.30" pyyaml requests
    "$ENV/bin/python" -c "import unsloth, vllm, trl, transformers, torch; print('unsloth', unsloth.__version__, '| vllm', vllm.__version__, '| trl', trl.__version__, '| transformers', transformers.__version__, '| torch', torch.__version__)"
    ;;
  data)
    # Lab Escape one-decision rows. With LAB_ROLLOUTS (the base model's own episodes on training games, from
    # `MODE=train_play bash scripts/04c_lab_escape.sh`) a share of the states are ones the model itself got
    # into; without it every state lies on the solver's path, which the model rarely reaches in a real game.
    lab_args=(decisions --size "${LAB_ROWS:-3000}" --seed 1 --output "$DATA/lab_train.jsonl")
    [[ -n "${LAB_KINDS:-}" ]] && lab_args+=(--kinds "$LAB_KINDS")
    if [[ -n "${LAB_ROLLOUTS:-}" ]]; then
      lab_args+=(--rollouts "$LAB_ROLLOUTS" --on-policy-share "${LAB_ON_POLICY:-0.5}")
    fi
    if [[ ! -s "$DATA/lab_train.jsonl" || -n "${LAB_ROLLOUTS:-}${LAB_KINDS:-}" ]]; then
      python3 "$ROOT/envs/lab_escape/generator.py" "${lab_args[@]}"
    fi
    build_args=(--data "$DATA" --size "$SIZE" --out "$DATA/unsloth_train.jsonl")
    [[ -n "${SHARES:-}" ]] && build_args+=(--shares "$SHARES")
    [[ -n "${RG_WEIGHTS:-}" ]] && build_args+=(--rg-weights "$RG_WEIGHTS")
    python3 "$ROOT/unsloth/build_dataset.py" "${build_args[@]}"
    ;;
  train)
    for env in chain_and_choose lab_escape; do
      rm -rf "$GYM_DIR/resources_servers/$env/"{app.py,game.py,solver.py,generator.py,configs}
      mkdir -p "$GYM_DIR/resources_servers/$env" && cp -r "$ROOT/envs/$env/." "$GYM_DIR/resources_servers/$env/"
    done
    # shellcheck source=scripts/_gym_serve.sh
    GYM_UP_LOG="${GYM_UP_LOG:-/tmp/gym_env_start_unsloth.log}"
    source "$ROOT/scripts/_gym_serve.sh"
    # No model server runs during training (the trainer owns the GPU), so Gym must not wait for one:
    # by default it shuts every server down after 600 s without a model endpoint.
    ( cd "$GYM_DIR" && source .venv/bin/activate &&
      gym_up_on_port "$HEAD_PORT" --resources-server chain_and_choose --resources-server reasoning_gym \
        --resources-server lab_escape --model-type vllm_model \
        ++model_endpoint_readiness_timeout_seconds=0 && echo "$GYM_UP_PID" > /tmp/gym_unsloth.pid )
    trap 'kill -- -"$(cat /tmp/gym_unsloth.pid)" 2>/dev/null || true' EXIT
    shift
    # TRAIN_FILE: another prompt file (for example data/sci_mcq/train.jsonl from unsloth/prescreen_mcq.py)
    "$ENV/bin/python" "$ROOT/unsloth/train_grpo.py" --data "${TRAIN_FILE:-$DATA/unsloth_train.jsonl}" --head-port "$HEAD_PORT" \
      --out "$CKPT" "$@" 2>&1 | tee -a "$CKPT.log"
    ;;
  merge)
    # BASE_MODEL: what the adapter was trained on, when that was not Qwen/Qwen3-8B (train ... --model <path>)
    "$ENV/bin/python" "$ROOT/unsloth/merge_lora.py" --base "${BASE_MODEL:-Qwen/Qwen3-8B}" --adapter "$CKPT/lora" --out "$CKPT/merged"
    ;;
  *) echo "usage: $0 setup|data|train [train_grpo.py options]|merge" >&2; exit 1 ;;
esac
