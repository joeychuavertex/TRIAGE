#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Base against candidate on a multiple-choice set (the GPQA development set), paired by question.

    python3 analysis/compare_mcq.py --base results/base/gpqa_dev.jsonl --candidate results/<run>/gpqa_dev.jsonl

Each file needs its <name>_materialized_inputs.jsonl beside it (gym eval run writes it): it maps a rollout to
its question. The difference is in points of mean accuracy per question, with a paired bootstrap 95% interval
over questions. "Better" or "worse" is only said when the interval excludes zero.
"""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path


def per_question(path: Path) -> dict[str, list[float]]:
    inputs = [json.loads(l) for l in open(str(path).replace(".jsonl", "_materialized_inputs.jsonl")) if l.strip()]
    # a materialized row carries the question's own index; the file has one row per repeat
    question = {m["_ng_task_index"]: m.get("uuid") or m.get("question") for m in inputs}
    out = defaultdict(list)
    for line in open(path):
        r = json.loads(line)
        out[question[r["_ng_task_index"]]].append(float(r["reward"]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--candidate", type=Path, required=True)
    ap.add_argument("--domains", type=Path, help="the benchmark JSONL, when it has a `domain` per question")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    b, c = per_question(a.base), per_question(a.candidate)
    keys = sorted(set(b) & set(c))
    domain = {}
    if a.domains:
        domain = {json.loads(l)["uuid"]: json.loads(l).get("domain") for l in open(a.domains)}
    rng = random.Random(0)

    def row(name: str, ks: list[str]) -> str:
        mb = [sum(b[k]) / len(b[k]) for k in ks]
        mc = [sum(c[k]) / len(c[k]) for k in ks]
        d = [y - x for x, y in zip(mb, mc)]
        boots = sorted(sum(rng.choices(d, k=len(d))) / len(d) for _ in range(10000))
        lo, hi = 100 * boots[250], 100 * boots[9750]
        verdict = "better" if lo > 0 else "worse" if hi < 0 else "no clear change"
        return (f"| {name} | {len(ks)} | {100 * sum(mb) / len(ks):.1f} | {100 * sum(mc) / len(ks):.1f} | "
                f"{100 * sum(d) / len(d):+.1f} | [{lo:+.1f}, {hi:+.1f}] | {verdict} |")

    lines = [f"# {a.candidate} against {a.base}", "",
             f"{len(keys)} questions are in both runs (base {len(b)}, candidate {len(c)}); "
             f"repeats per question: base {len(next(iter(b.values())))}, candidate {len(next(iter(c.values())))}.", "",
             "| group | questions | base % | candidate % | Δ | 95% interval | verdict |", "|---|---|---|---|---|---|---|",
             row("all", keys)]
    for dom in sorted({domain.get(k) for k in keys} - {None}):
        lines.append(row(dom, [k for k in keys if domain.get(k) == dom]))
    text = "\n".join(lines) + "\n"
    print(text)
    if a.out:
        a.out.write_text(text)


if __name__ == "__main__":
    main()
