#!/usr/bin/env bash
# STEP 1b — TALES baseline with NeMo Gym (eval box, vLLM already running on :10240).
#   RUN=base bash scripts/01b_eval_tales.sh
#   RUN=base_nothink MAX_OUT=512 HEAD_PORT=11002 \
#     EXTRA="++policy_model.responses_api_models.vllm_model.extra_body.chat_template_kwargs.enable_thinking=false" \
#     bash scripts/01b_eval_tales.sh             # the second, comparable run for BLADE (step 2a)
# Safe to run while scripts/01_eval_gpqa.sh is running: it starts its own Gym servers on a second
# head-server port and shares the one vLLM server.
#
# TALES = 122 text-adventure games from five frameworks: TextWorld 10, TextWorld Express 16, ALFWorld 12,
# ScienceWorld 30, Jericho 54. NeMo Gym ships it as the `tales` resources server (multi-turn, Gymnasium-style).
#
# Protocol (keep it fixed for every run you compare):
#   122 games x 5 repeats, 100 steps per episode, one fixed game seed, the full history as context,
#   Qwen3 thinking mode, temperature 0.6, top_p 0.95, up to 4,096 output tokens per step.
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"   # uv lives here; Gym needs it to start its servers
RUN="${RUN:-base}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
GYM_DIR="${GYM_DIR:-$HOME/Gym}"
OUT_DIR="$ROOT/results/$RUN"
STEPS="${STEPS:-100}"
REPEATS="${REPEATS:-5}"
MAX_OUT="${MAX_OUT:-4096}"
CONCURRENCY="${CONCURRENCY:-64}"   # vLLM serves 64 sequences; use 32 while GPQA is still running
HEAD_PORT="${HEAD_PORT:-11001}"
FRAMEWORKS="${FRAMEWORKS:-textworld,textworld_express,alfworld,scienceworld,jericho}"
# SET=dev plays the development games instead: other instances of the same game families, never the 122
# evaluated ones (analysis/make_tales_inputs.py). Use it to decide between training runs; keep SET=eval for
# the final number. Its files are named tales_dev*, so both sets can sit in one results folder.
SET="${SET:-eval}"
PER_GAME="${PER_GAME:-1}"
NAME="tales"; [[ "$SET" != "eval" ]] && NAME="tales_$SET"
mkdir -p "$OUT_DIR"

# 1b-0. TextWorld Express and ScienceWorld start a Java gateway
if ! command -v java >/dev/null; then
  sudo DEBIAN_FRONTEND=noninteractive apt-get update -qq
  sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq default-jre-headless
fi

cd "$GYM_DIR"
source .venv/bin/activate

# 1b-1. first fix (see scripts/patch_tales.py): serialise game calls inside the tales server
python3 "$ROOT/scripts/patch_tales.py" server "$GYM_DIR"

# 1b-1b. start the tales servers (agent + tales resources server + vllm_model proxy). The first start builds
#       the server's venv and installs tale-suite. max_steps is the agent's turn limit: the config default is 25.
# shellcheck source=scripts/_gym_serve.sh
GYM_UP_LOG="${GYM_UP_LOG:-/tmp/gym_env_start_tales.log}"
source "$ROOT/scripts/_gym_serve.sh"
start_servers() {
  gym_up_on_port "$HEAD_PORT" --resources-server tales --model-type vllm_model \
    "++tales_gymnasium_agent.responses_api_agents.gymnasium_agent.max_steps=$STEPS" \
    ${EXTRA:-}     # model-server settings (for example enable_thinking=false) are read here, at server start
}
start_servers
trap gym_down EXIT

# 1b-2. second fix (see scripts/patch_tales.py): ALFWorld on Python 3.13. It needs the server's venv, which the
#       start above built. The server imports the patched module on the first ALFWorld reset, so this is in time.
TALES_PY="$GYM_DIR/resources_servers/tales/.venv/bin/python"
"$TALES_PY" "$ROOT/scripts/patch_tales.py" textworld

# 1b-3. one input row per game
"$TALES_PY" "$ROOT/analysis/make_tales_inputs.py" --output "$OUT_DIR/${NAME}_inputs.jsonl" \
  --frameworks "$FRAMEWORKS" --max-episode-steps "$STEPS" --set "$SET" --per-game "$PER_GAME"

# 1b-4. collect rollouts. --interleave-repeats plays every game once before any game twice, so a partial run
#       is still a complete (smaller) sample. --resume keeps finished episodes. All games run inside the one
#       tales server process, so if a game engine crashes it, every episode in flight fails with it: restart
#       the servers and resume, a few times at most.
expected=$(( $(wc -l < "$OUT_DIR/${NAME}_inputs.jsonl") * REPEATS ))
for attempt in $(seq 1 "${MAX_ATTEMPTS:-6}"); do
  gym eval run --no-serve --resume --interleave-repeats \
    --agent tales_gymnasium_agent \
    --input "$OUT_DIR/${NAME}_inputs.jsonl" \
    --num-repeats "$REPEATS" \
    --temperature 0.6 --top-p 0.95 --max-output-tokens "$MAX_OUT" \
    --concurrency "$CONCURRENCY" \
    --output "$OUT_DIR/$NAME.jsonl" \
    "++head_server.port=$HEAD_PORT" \
    ${EXTRA:-} || true
  have=$(wc -l < "$OUT_DIR/$NAME.jsonl")
  echo "attempt $attempt: $have / $expected episodes"
  [[ "$have" -ge "$expected" ]] && break
  cp "$GYM_UP_LOG" "$GYM_UP_LOG.attempt$attempt"
  gym_down; start_servers
done

echo
echo "Artifacts in $OUT_DIR:"
ls -1 "$OUT_DIR"
