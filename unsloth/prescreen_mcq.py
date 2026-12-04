#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Keep the multiple-choice questions a served model gets right only some of the time.

    python unsloth/prescreen_mcq.py --pool data/sci_mcq/pool.jsonl --out data/sci_mcq/train.jsonl

GRPO learns from a prompt only when its samples earn different rewards. A question the model always gets
right, or never, gives none. This asks the served model (vLLM on :10240, thinking mode, the evaluation's
temperature) each question --samples times under the training token budget, and writes the questions with
at least one right and one wrong answer. Every answer count is kept in <out>.screen.jsonl, so the choice can
be redone without asking again; a rerun continues from that file.

Grading is the chain_and_choose rule: the last `Answer: X` after the reasoning; no such line is wrong, and
so is reasoning that never ended (cut off at the budget).
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

_ANSWER_LINE = re.compile(r"answer\s*\**\s*[:：]\s*\**\s*[\(\[\{]?\s*([A-D])\b", re.IGNORECASE)  # = envs/chain_and_choose/app.py
_BOXED = re.compile(r"\\boxed\{\s*(?:\\text\{)?\s*([A-D])\s*\}?\s*\}")


def extract_letter(content: str | None) -> str | None:
    text = content or ""  # vLLM's reasoning parser has already removed the reasoning; cut-off reasoning leaves nothing
    found = _ANSWER_LINE.findall(text) or _BOXED.findall(text)
    return found[-1].upper() if found else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pool", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--url", default="http://localhost:10240/v1")
    ap.add_argument("--samples", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=6000, help="about the completion budget of training")
    ap.add_argument("--concurrency", type=int, default=24)
    ap.add_argument("--max-per-source", type=int, default=0, help="cap on kept questions per source (0: no cap)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    pool = [json.loads(l) for l in open(a.pool) if l.strip()]
    screen_path = a.out.with_suffix(".screen.jsonl")
    done = {}
    if screen_path.exists():
        for l in open(screen_path):
            d = json.loads(l)
            done[d["task_id"]] = d
    model = requests.get(a.url + "/models", timeout=30).json()["data"][0]["id"]
    todo = [r for r in pool if r["task_id"] not in done]
    print(f"{len(pool)} questions, {len(done)} already screened; asking {model} {a.samples} times each", flush=True)

    def ask(r: dict) -> dict:
        body = {"model": model, "messages": r["responses_create_params"]["input"], "n": a.samples,
                "temperature": 0.6, "top_p": 0.95, "max_tokens": a.max_tokens}
        for attempt in range(3):
            try:
                reply = requests.post(a.url + "/chat/completions", json=body, timeout=3600)
                if reply.status_code == 200:
                    choices = reply.json()["choices"]
                    letters = [extract_letter(c["message"].get("content")) for c in choices]
                    return {"task_id": r["task_id"], "letters": letters, "right": sum(l == r["expected_answer"] for l in letters),
                            "cut_off": sum(c.get("finish_reason") == "length" for c in choices), "samples": len(letters)}
                error = f"HTTP {reply.status_code} {reply.text[:200]}"
            except requests.exceptions.RequestException as e:
                error = repr(e)
        raise RuntimeError(f"the model server did not answer: {error}")

    with ThreadPoolExecutor(a.concurrency) as ex, open(screen_path, "a") as f:
        for i, d in enumerate(ex.map(ask, todo), 1):
            done[d["task_id"]] = d
            f.write(json.dumps(d) + "\n")
            f.flush()
            if i % 100 == 0:
                print(f"  {i} of {len(todo)}", flush=True)

    kept, table = defaultdict(list), defaultdict(Counter)
    for r in pool:
        d = done[r["task_id"]]
        key = (r["metadata"]["generator"], r["metadata"].get("subject"))
        kind = "always" if d["right"] == d["samples"] else "never" if d["right"] == 0 else "sometimes"
        table[key][kind] += 1
        table[key]["right"] += d["right"]
        table[key]["asked"] += d["samples"]
        table[key]["cut_off"] += d["cut_off"]
        if kind == "sometimes":
            r["metadata"]["base_right"] = f"{d['right']}/{d['samples']}"
            kept[r["metadata"]["generator"]].append(r)
    rng = random.Random(a.seed)
    out = []
    for source, rows in sorted(kept.items()):
        rng.shuffle(rows)
        out += rows[: a.max_per_source] if a.max_per_source else rows
    rng.shuffle(out)
    with open(a.out, "w") as f:
        for r in out:
            f.write(json.dumps({**r, "env": "chain_and_choose"}, ensure_ascii=False) + "\n")
    print(f"{'source':14s} {'subject':26s} {'n':>5s} {'right %':>8s} {'always':>7s} {'sometimes':>10s} {'never':>6s} {'cut off %':>10s}")
    for (g, s), c in sorted(table.items()):
        n = c["always"] + c["sometimes"] + c["never"]
        print(f"{g:14s} {str(s):26s} {n:5d} {100 * c['right'] / c['asked']:8.1f} {c['always']:7d} {c['sometimes']:10d} {c['never']:6d} "
              f"{100 * c['cut_off'] / c['asked']:10.1f}")
    print(f"wrote {len(out)} sometimes-right questions to {a.out}: {dict(Counter(r['metadata']['generator'] for r in out))}")


if __name__ == "__main__":
    main()
