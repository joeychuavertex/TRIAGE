#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Step 6: did training move the failure classes we targeted?

Compares two analyze_gpqa.py output directories (same 198 tasks, same protocol):
headline metrics, a paired bootstrap CI over tasks for the pass@1 delta, failure-label
counts, per-domain pass@1, and task bucket transitions.

    python analysis/compare_runs.py --base results/base/analysis --candidate results/unsloth_grpo/analysis \
        --out results/unsloth_grpo/compare_vs_base.md
"""

import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path


def load(d: Path):
    s = json.loads((d / "summary.json").read_text())
    tasks = {r["task_id"]: r for r in csv.DictReader(open(d / "per_task.csv"))}
    rolls = list(csv.DictReader(open(d / "per_rollout.csv")))
    return s, tasks, rolls


def paired_bootstrap(base: dict, cand: dict, n: int = 10000, seed: int = 0) -> tuple[float, float, float]:
    ids = sorted(set(base) & set(cand))
    diffs = [float(cand[i]["pass_rate"]) - float(base[i]["pass_rate"]) for i in ids]
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(diffs) for _ in diffs) / len(diffs) for _ in range(n))
    return 100 * sum(diffs) / len(diffs), 100 * means[int(0.025 * n)], 100 * means[int(0.975 * n)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--candidate", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    sb, tb, rb = load(a.base)
    sc, tc, rc = load(a.candidate)

    d, lo, hi = paired_bootstrap(tb, tc)
    L = ["# Base vs candidate on GPQA Diamond\n"]
    L.append("| metric | base | candidate | Δ |\n|---|---|---|---|")
    for k in sb["metrics"]:
        b, c = sb["metrics"][k], sc["metrics"].get(k)
        L.append(f"| {k} | {b} | {c} | {round(c - b, 2) if c is not None else '-'} |")
    verdict = "significant at 95%" if lo > 0 or hi < 0 else "NOT significant at 95% (the CI includes 0)"
    L.append(f"\npass@1 Δ = **{d:+.2f} pts**, paired bootstrap 95% CI over tasks [{lo:+.2f}, {hi:+.2f}] — {verdict}.\n")

    lb = Counter(r["label"] for r in rb if r["label"] != "PASS")
    lc = Counter(r["label"] for r in rc if r["label"] != "PASS")
    L.append("## Failure labels (rollout counts) — did the targeted classes shrink?\n")
    L.append("| label | base | candidate | Δ | targeted by this run? |\n|---|---|---|---|---|")
    targeted = {"UK_unstable": "yes (C2)", "BI_truncated": "yes (C1)", "BI_format": "yes (C1)", "BI_mismatch": "yes (C3)"}
    for k in sorted(set(lb) | set(lc), key=lambda k: -lb.get(k, 0)):
        L.append(f"| `{k}` | {lb.get(k, 0)} | {lc.get(k, 0)} | {lc.get(k, 0) - lb.get(k, 0):+d} | {targeted.get(k, 'no (control)')} |")
    # Fixed partition: group tasks by their dominant failure label IN THE BASE RUN, then compare pass rates.
    # Per-run labels move when a task changes bucket, so this is the fair "did the targeted tasks improve" view.
    base_task_label = {}
    for tid, t in tb.items():
        c = Counter(r["label"] for r in rb if str(r["task"]) == str(t["task"]) and r["label"] != "PASS")
        base_task_label[tid] = c.most_common(1)[0][0] if c else "ALWAYS_PASS"
    L.append("\n### Same tasks, grouped by their base-run label (the fair control)\n")
    L.append("| base-run task label | tasks | base pass@1 % | candidate pass@1 % | Δ | targeted? |\n|---|---|---|---|---|---|")
    groups = Counter(base_task_label.values())
    for g, n in groups.most_common():
        ids = [i for i, l in base_task_label.items() if l == g and i in tc]
        bp = 100 * sum(float(tb[i]["pass_rate"]) for i in ids) / len(ids)
        cp = 100 * sum(float(tc[i]["pass_rate"]) for i in ids) / len(ids)
        L.append(f"| `{g}` | {n} | {bp:.1f} | {cp:.1f} | {cp - bp:+.1f} | {targeted.get(g, 'no (control)')} |")
    L.append(f"\nTruncated rollouts: {sb['truncation_pct_of_rollouts']}% → {sc['truncation_pct_of_rollouts']}%. "
             f"Median tokens of correct answers: {sb['median_out_tokens']['correct']} → {sc['median_out_tokens']['correct']}.\n")

    L.append("## Per domain pass@1\n")
    L.append("| domain | base | candidate | Δ |\n|---|---|---|---|")
    for dom, v in sb["per_domain"].items():
        c = sc["per_domain"].get(dom, {}).get("pass@1_pct")
        L.append(f"| {dom} | {v['pass@1_pct']} | {c} | {round(c - v['pass@1_pct'], 2) if c is not None else '-'} |")

    trans = Counter((tb[i]["bucket"], tc[i]["bucket"]) for i in set(tb) & set(tc))
    L.append("\n## Task bucket transitions (base → candidate)\n")
    L.append("| from \\ to | always | sometimes | never |\n|---|---|---|---|")
    for f in ("always", "sometimes", "never"):
        L.append(f"| {f} | " + " | ".join(str(trans.get((f, t), 0)) for t in ("always", "sometimes", "never")) + " |")
    L.append("\nRead this as a control experiment: KG labels were not targeted, so they should stay roughly flat. "
             "If they move as much as the targeted labels, the change is more likely noise or a general shift than the intended effect.")
    a.out.write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
