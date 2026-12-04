#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Pick the GRPO prompts for the Unsloth run from the step-4 files, balanced by environment.

    python unsloth/build_dataset.py --data data/gpqa_targeted --size 800 --out data/gpqa_targeted/unsloth_train.jsonl

Reasoning Gym rows are drawn evenly over the tasks present in rg_train.jsonl. Those are the "trained"
tasks of the step-1c evaluation; its "held_out" tasks never appear here, and its items come from other
seeds (9001.. against 101.. here). Each output row is the NeMo Gym row plus `env`, the name of the
resources server that scores it.
"""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

RG_SUFFIX = "\n\nThink step by step. Then give only your final answer inside <answer></answer> tags."  # = build_mix.py


def read(p: Path) -> list[dict]:
    return [json.loads(l) for l in open(p) if l.strip()] if p.exists() else []


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--size", type=int, default=800)
    ap.add_argument("--shares", default="reasoning_gym=0.4,chain_and_choose=0.3,lab_escape=0.3")
    ap.add_argument("--rg-weights", default="", help="task=weight,... for Reasoning Gym; unlisted tasks weigh 1, "
                    "0 drops a task (one already solved, or one whose answers do not fit the training token budget)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    shares = {k: float(v) for k, v in (kv.split("=") for kv in a.shares.split(","))}

    pools: dict[str, list[dict]] = {"chain_and_choose": read(a.data / "chain_train.jsonl"), "lab_escape": read(a.data / "lab_train.jsonl")}
    by_task = defaultdict(list)
    for r in read(a.data / "rg_train.jsonl"):
        last = [m for m in r["responses_create_params"]["input"] if m.get("role") == "user"][-1]
        if "<answer>" not in last["content"]:
            last["content"] += RG_SUFFIX
        by_task[r["metadata"]["source_dataset"]].append(r)
    for rows in list(pools.values()) + list(by_task.values()):
        rng.shuffle(rows)
    weights = {k: float(v) for k, v in (kv.split("=") for kv in a.rg_weights.split(",") if kv)}
    unknown = set(weights) - set(by_task)
    if unknown:
        raise SystemExit(f"--rg-weights: no rows for {sorted(unknown)}; tasks present: {sorted(by_task)}")
    rg, tasks = [], [t for t in sorted(by_task) if weights.get(t, 1.0) > 0]
    credit = dict.fromkeys(tasks, 0.0)
    while tasks and any(by_task[t] for t in tasks):  # weighted round-robin over tasks
        for t in tasks:
            credit[t] += weights.get(t, 1.0)
            while credit[t] >= 1 and by_task[t]:
                rg.append(by_task[t].pop())
                credit[t] -= 1
            if not by_task[t]:
                credit[t] = 0.0
    pools["reasoning_gym"] = rg

    present = {k: v for k, v in shares.items() if pools.get(k)}
    total = sum(present.values())
    out = []
    for env, share in present.items():
        n = round(a.size * share / total)
        out += [dict(r, env=env) for r in pools[env][:n]]
    rng.shuffle(out)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    counts = defaultdict(int)
    for r in out:
        counts[r["env"] if r["env"] != "reasoning_gym" else f"reasoning_gym:{r['metadata']['source_dataset']}"] += 1
    print(f"wrote {len(out)} rows to {a.out}")
    for k in sorted(counts):
        print(f"  {k}: {counts[k]}")
    missing = [k for k in shares if k not in present]
    if missing:
        print(f"  (no rows found for: {', '.join(missing)})")


if __name__ == "__main__":
    main()
