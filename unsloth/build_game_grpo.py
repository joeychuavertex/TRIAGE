#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""GRPO prompts from TALES TRAINING games: points of the model's own episodes, each one a single move to train.

    python3 unsloth/build_game_grpo.py --rollouts results/base/tales_train.jsonl \
        --inputs results/base/tales_train_materialized_inputs.jsonl --url http://127.0.0.1:11200 \
        --out data/game_grpo/train.jsonl

Needs envs/tales_step/server.py running. Every recorded episode is replayed through it once, which gives the
score after each move (the rollouts only keep the final score) and shows whether the game replays the same
way. A row is a point of an episode: the game so far as the prompt, and what is needed to put the game back
there (`game`, `commands`). unsloth/train_grpo.py --game-chain-steps rewards the model's move from that point.

Which points: rewards must differ between the samples of a prompt, or GRPO learns nothing from it. Points
from which the recorded episode scored within the next --horizon moves are ones where the model sometimes
makes progress and sometimes does not, so --near-share of the rows are taken from those; the rest are any
other point. Points after an episode stopped replaying as recorded are not used. --max-per-game keeps easy
games from filling the file.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_game_sft import _text, turns  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rollouts", type=Path, required=True)
    ap.add_argument("--inputs", type=Path, required=True)
    ap.add_argument("--url", default="http://127.0.0.1:11200")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--size", type=int, default=2000)
    ap.add_argument("--horizon", type=int, default=4, help="moves after the trained one that count (= --game-chain-steps)")
    ap.add_argument("--near-share", type=float, default=0.7)
    ap.add_argument("--max-per-game", type=int, default=80)
    ap.add_argument("--max-history-chars", type=int, default=10000, help="skip points whose game so far is longer (about 3,000 tokens)")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)

    inputs = [json.loads(l) for l in open(a.inputs) if l.strip()]
    rows = [json.loads(l) for l in open(a.rollouts) if l.strip()]
    for m in inputs:
        if m.get("set") != "train":
            raise SystemExit(f"{a.inputs} holds a row from set {m.get('set')!r}: only training games may be trained on")

    def replay(r: dict) -> dict:
        m = inputs[r["_ng_task_index"]]
        ts = turns(r)
        commands = [t["command"] for t in ts]
        reply = requests.post(a.url + "/open", timeout=1800, json={
            "framework": m["framework"], "task_no": m["task_no"], "split": m["split"], "seed": m["seed"], "commands": commands})
        if reply.status_code != 200:
            return {"m": m, "error": reply.text[:200]}
        body = reply.json()
        requests.post(a.url + "/close", json={"sid": body["sid"]}, timeout=60)
        trace = body["trace"]
        # how far the replay shows what the model saw: trace[i + 1] is the reply to command i
        same = 0
        for t, state in zip(ts, trace[1:]):
            if t["reply"] is not None and t["reply"].strip() != state["observation"].strip():
                break
            same += 1
        system = [{"role": h["role"], "content": _text(h.get("content"))}
                  for h in r["responses_create_params"]["input"] if h["role"] == "system"]
        return {"m": m, "commands": commands, "trace": trace, "same": same, "system": system,
                "recorded": float((r.get("info") or {}).get("norm_score") or 0.0)}

    with ThreadPoolExecutor(a.workers) as pool:
        episodes = list(pool.map(replay, rows))

    stats = defaultdict(Counter)
    near, other, seen = defaultdict(list), defaultdict(list), set()
    for e in episodes:
        fw = e["m"]["framework"]
        stats[fw]["episodes"] += 1
        if "error" in e:
            stats[fw]["could not replay"] += 1
            continue
        commands, trace = e["commands"], e["trace"]
        stats[fw]["replayed to the end as recorded"] += e["same"] == len(commands)
        stats[fw]["final score as recorded"] += abs(trace[-1]["score"] - e["recorded"]) < 1e-6
        messages = e["system"] + [{"role": "user", "content": trace[0]["observation"]}]
        for t in range(min(e["same"] + 1, len(commands))):  # the point before command t
            if t:
                messages = messages + [{"role": "assistant", "content": commands[t - 1]},
                                       {"role": "user", "content": trace[t]["observation"]}]
            if trace[t]["done"] or trace[t]["score"] >= 1.0:
                break
            if sum(len(x["content"]) for x in messages) > a.max_history_chars:
                break
            key = json.dumps(messages)
            if key in seen:
                continue
            seen.add(key)
            ahead = trace[t + 1: t + 2 + a.horizon]
            scored = any(s["score"] > trace[t]["score"] for s in ahead)
            row = {
                "env": "tales", "responses_create_params": {"input": messages},
                "game": {k: e["m"][k] for k in ("framework", "task_no", "game", "split", "seed")},
                "commands": commands[:t], "state_kind": "near_progress" if scored else "other",
                "metadata": {"source_dataset": f"{fw}/{e['m']['game']}", "turn": t, "score": trace[t]["score"]},
            }
            (near if scored else other)[(fw, e["m"]["game"])].append(row)

    def take(pool_: dict, n: int) -> list[dict]:
        """Round-robin over games, so each game gives about the same number of points."""
        for v in pool_.values():
            rng.shuffle(v)
        out, i = [], 0
        while len(out) < n and any(len(v) > i for v in pool_.values()):
            for game in sorted(pool_):
                if len(pool_[game]) > i and i < a.max_per_game and len(out) < n:
                    out.append(pool_[game][i])
            i += 1
            if i >= a.max_per_game:
                break
        return out

    picked = take(near, int(a.size * a.near_share))
    picked += take(other, a.size - len(picked))
    rng.shuffle(picked)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        for row in picked:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    for fw, c in sorted(stats.items()):
        print(f"{fw}: {dict(c)}")
    print(f"points available: {sum(map(len, near.values()))} near progress, {sum(map(len, other.values()))} other, "
          f"from {len(set(near) | set(other))} games")
    print(f"wrote {len(picked)} rows to {a.out}: {dict(Counter(r['state_kind'] for r in picked))}; "
          f"{dict(Counter(r['game']['framework'] for r in picked))}")
    per_game = Counter(r["metadata"]["source_dataset"] for r in picked)
    print("rows per game: " + ", ".join(f"{g} {n}" for g, n in sorted(per_game.items())))


if __name__ == "__main__":
    main()
