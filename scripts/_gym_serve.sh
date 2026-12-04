#!/usr/bin/env bash
# Helpers for collecting rollouts from your own JSONL: `gym eval run --input` only works with --no-serve,
# so the servers are started separately first. Source this file, then:
#   gym_up --resources-server chain_and_choose --model-type vllm_model
#   gym eval run --no-serve --input rows.jsonl --output out.jsonl ...
#   gym_down
GYM_UP_LOG="${GYM_UP_LOG:-/tmp/gym_env_start.log}"

gym_up() {
  setsid gym env start "$@" > "$GYM_UP_LOG" 2>&1 &
  GYM_UP_PID=$!
  echo "gym env start (pid $GYM_UP_PID), log: $GYM_UP_LOG"
  # First start builds a venv per server (Reasoning Gym's takes a few minutes).
  for _ in $(seq 1 180); do
    sleep 5
    if ! kill -0 "$GYM_UP_PID" 2>/dev/null; then
      echo "gym env start exited early; see $GYM_UP_LOG" >&2; return 1
    fi
    # the summary line goes to stderr
    status="$(gym env status 2>&1 | grep -E 'servers found' | tail -1 || true)"
    if [[ "$status" == *"(0 healthy"* ]]; then continue; fi
    if [[ "$status" == *" 0 unhealthy"* ]]; then echo "$status"; return 0; fi
  done
  echo "servers not healthy after 15 min; see $GYM_UP_LOG" >&2
  return 1
}

gym_down() {
  if [[ -n "${GYM_UP_PID:-}" ]]; then
    kill -- -"$GYM_UP_PID" 2>/dev/null || kill "$GYM_UP_PID" 2>/dev/null || true
    sleep 3
  fi
}

# Same as gym_up, but on its own head-server port, so a second set of servers can run next to another
# `gym eval run` (which owns the default port 11000). `gym env status` lists every server on the machine,
# so here we wait on this head server's own list instead.
#   gym_up_on_port 11001 --resources-server tales --model-type vllm_model
#   gym eval run --no-serve ... ++head_server.port=11001
gym_up_on_port() {
  local port="$1"; shift
  setsid gym env start "$@" "++head_server.port=$port" > "$GYM_UP_LOG" 2>&1 &
  GYM_UP_PID=$!
  echo "gym env start (pid $GYM_UP_PID, head server :$port), log: $GYM_UP_LOG"
  for _ in $(seq 1 180); do
    sleep 5
    if ! kill -0 "$GYM_UP_PID" 2>/dev/null; then
      echo "gym env start exited early; see $GYM_UP_LOG" >&2; return 1
    fi
    urls="$(curl -sf "http://127.0.0.1:$port/server_instances" 2>/dev/null \
      | python3 -c 'import json,sys; print(" ".join(s["url"] for s in json.load(sys.stdin)))' 2>/dev/null || true)"
    [[ -z "$urls" ]] && continue
    up=1
    for u in $urls; do curl -s -o /dev/null --max-time 3 "$u/" || up=0; done
    if [[ "$up" == 1 ]]; then echo "servers up: $urls"; return 0; fi
  done
  echo "servers not up after 15 min; see $GYM_UP_LOG" >&2
  return 1
}
