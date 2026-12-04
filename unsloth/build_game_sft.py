#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Supervised examples from the model's own good TALES episodes on TRAINING games.

    python unsloth/build_game_sft.py --rollouts results/base/tales_train.jsonl \
        --inputs results/base/tales_train_materialized_inputs.jsonl --out data/game_sft/train.jsonl

Why the model's own episodes and not solver walkthroughs: a walkthrough is commands only. Trained on those,
the model learns to answer without reasoning, and without reasoning it scores about half as much on TALES
(11.3% against 19.7% for the base model). Its own episodes keep the reasoning of every turn.

Which episodes: an episode is kept when it won, or when it is the better of its game instance's repeats and
scored above zero. It is cut after the turn where its best score was reached, so nothing after the last
progress is imitated. Within a kept episode a turn is a training target unless its command was empty,
rejected by the game, or a repeat of one of the two commands before it; such turns stay in the history,
because that is what the model really saw.

One output row per target turn: `messages` (system prompt, observations, earlier commands) and the target
`reasoning` and `command`. unsloth/train_sft.py trains on the target only.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

_REJECTED = re.compile(  # = analysis/analyze_tales.py
    r"^(nothing happens|no known action matches|unknown action|that's not a verb i recogni[sz]e|i beg your pardon|"
    r"you can't see any such thing|i don't know the word|i don't understand|you used the word .* in a way|"
    r"that sentence isn't one i recogni[sz]e|i only understood you as far as|you can't use multiple objects|"
    r"ambiguous request)",
    re.IGNORECASE,
)


def _text(content) -> str:
    if isinstance(content, list):
        return "".join(c.get("text") or "" for c in content if isinstance(c, dict))
    return content or ""


def turns(row: dict) -> list[dict]:
    """Each assistant turn: its reasoning, its command, and the game's reply (None for the last turn)."""
    out, cur = [], None
    for item in (row.get("response") or {}).get("output") or []:
        kind, role = item.get("type"), item.get("role")
        if kind == "reasoning":
            cur = cur or {"reasoning": "", "command": "", "reply": None}
            cur["reasoning"] += "".join(s.get("text") or "" for s in item.get("summary") or []) or _text(item.get("content"))
        elif kind == "message" and role == "assistant":
            cur = cur or {"reasoning": "", "command": "", "reply": None}
            cur["command"] += _text(item.get("content"))
        elif kind == "message" and role == "user" and cur is not None:
            cur["reply"] = _text(item.get("content"))
            out.append(cur)
            cur = None
    if cur is not None:
        out.append(cur)
    for t in out:
        t["reasoning"], t["command"] = t["reasoning"].strip(), t["command"].strip()
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rollouts", type=Path, required=True)
    ap.add_argument("--inputs", type=Path, required=True, help="<name>_materialized_inputs.jsonl written by gym eval run")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-per-game", type=int, default=120, help="cap on target turns per game, so easy games do not dominate")
    ap.add_argument("--max-history-chars", type=int, default=60000, help="skip turns whose history is longer")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)

    inputs = [json.loads(l) for l in open(a.inputs) if l.strip()]
    rows = [json.loads(l) for l in open(a.rollouts) if l.strip()]
    for m in inputs:
        if m.get("set") != "train":
            raise SystemExit(f"{a.inputs} holds a row from set {m.get('set')!r}: only training games may be imitated")

    by_instance = defaultdict(list)
    for r in rows:
        m = inputs[r["_ng_task_index"]]
        norm = (r.get("info") or {}).get("norm_score")
        if norm is None:
            raise SystemExit("rollout has no info.norm_score: run scripts/patch_tales.py before collecting rollouts")
        by_instance[(m["framework"], m["game"], m["split"], m["seed"])].append((float(norm), r, m))

    kept, why = [], Counter()
    for key, eps in by_instance.items():
        best = max(n for n, _, _ in eps)
        for norm, r, m in eps:
            won = bool((r.get("info") or {}).get("won")) or norm >= 1.0
            if won:
                why["won"] += 1
            elif norm > 0 and norm == best and (len(eps) == 1 or any(n < norm for n, _, _ in eps)):
                why["best of its instance"] += 1
            else:
                why["dropped"] += 1
                continue
            kept.append((norm, r, m, won))

    by_game = defaultdict(list)
    skipped = Counter()
    for norm, r, m, won in kept:
        ts = turns(r)
        if not won:  # cut after the last turn whose reply raised the score
            scores = (r.get("info") or {}).get("score_trace")
            last = None
            if scores:
                last = max((i for i in range(len(scores)) if scores[i] > (scores[i - 1] if i else 0)), default=None)
            if last is None:
                skipped["no score trace for a partial episode"] += 1
                continue
            ts = ts[: last + 1]
        history = list((r.get("responses_create_params") or {}).get("input") or [])
        history = [{"role": h["role"], "content": _text(h.get("content"))} for h in history]
        recent: list[str] = []
        for t in ts:
            cmd = t["command"]
            ok = bool(cmd) and bool(t["reasoning"]) and cmd.lower() not in recent[-2:]
            if ok and t["reply"] is not None and _REJECTED.match(t["reply"].strip()):
                ok = False
            if ok and sum(len(h["content"]) for h in history) <= a.max_history_chars:
                by_game[(m["framework"], m["game"])].append({
                    "messages": [dict(h) for h in history], "reasoning": t["reasoning"], "command": cmd,
                    "framework": m["framework"], "game": m["game"], "split": m["split"], "seed": m["seed"],
                    "episode_score": norm, "episode_won": won,
                })
            else:
                skipped["turn not a target"] += 1
            recent.append(cmd.lower())
            history.append({"role": "assistant", "content": cmd})
            if t["reply"] is not None:
                history.append({"role": "user", "content": t["reply"]})

    out = []
    for game, samples in sorted(by_game.items()):
        rng.shuffle(samples)
        out += samples[: a.max_per_game]
    rng.shuffle(out)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        for s in out:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    print(f"episodes: {len(rows)} played, kept {dict(why)}")
    print(f"skipped: {dict(skipped)}")
    per_fw = Counter(s["framework"] for s in out)
    print(f"wrote {len(out)} target turns from {len(by_game)} games to {a.out}: {dict(per_fw)}")
    for (fw, game), samples in sorted(by_game.items()):
        print(f"  {fw:18s} {game:55s} {min(len(samples), a.max_per_game):4d} of {len(samples)}")


if __name__ == "__main__":
    main()
