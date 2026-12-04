#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Summarise Chain-and-Choose rollouts: pass rate by generator and chain length,
which mistake the model makes when wrong, and whether each slice is in GRPO's
useful difficulty band.

GRPO learns only from groups with reward variance. A slice the base model always
solves (or never solves) produces zero advantages. We want per-prompt pass rates
roughly between 0.2 and 0.8 at the group size used in training.
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollouts", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.rollouts) if l.strip()]

    by_slice = defaultdict(list)
    by_task = defaultdict(list)
    errors = defaultdict(Counter)
    for r in rows:
        gen = r.get("generator") or (r.get("metadata") or {}).get("generator", "?")
        steps = r.get("n_steps") or (r.get("metadata") or {}).get("n_steps", 0)
        by_slice[(gen, steps)].append(r["reward"])
        by_task[r.get("_ng_task_index", r.get("task_id"))].append(r["reward"])
        if r["reward"] < 1:
            errors[gen][r.get("chosen_error_model", "unknown")] += 1

    informative = sum(0 < sum(v) < len(v) for v in by_task.values()) / max(1, len(by_task))
    L = ["# Chain-and-Choose difficulty probe\n",
         f"{len(rows)} rollouts, {len(by_task)} prompts. Prompts with reward variance across repeats "
         f"(GRPO-informative): **{100 * informative:.1f}%**\n",
         "| generator | steps | rollouts | pass rate | band |", "|---|---|---|---|---|"]
    for (gen, steps), rs in sorted(by_slice.items()):
        p = sum(rs) / len(rs)
        band = "too easy" if p > 0.85 else ("too hard" if p < 0.15 else "useful")
        L.append(f"| {gen} | {steps} | {len(rs)} | {p:.2f} | {band} |")
    L.append("\n## Which mistake, when wrong\n")
    for gen, c in sorted(errors.items()):
        tot = sum(c.values())
        L.append(f"- **{gen}**: " + ", ".join(f"{k} {100 * v / tot:.0f}%" for k, v in c.most_common()))
    L.append("\nIf most slices are 'too easy', raise --min-steps/--max-steps; if 'too hard', lower them, then regenerate.")
    a.out.write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
