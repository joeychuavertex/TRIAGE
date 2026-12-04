#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Step 1c: score a Reasoning Gym run, and optionally compare it with an earlier run.

Reads the rollouts written by scripts/01c_eval_reasoning_gym.sh. An item is one generated question,
identified by its line number in the item file; each item is answered several times (repeats).

    python analysis/analyze_rg.py --rollouts results/base/rg.jsonl --inputs results/base/rg_inputs.jsonl --out results/base/rg_analysis
    python analysis/analyze_rg.py --rollouts results/unsloth_grpo/rg.jsonl --inputs results/unsloth_grpo/rg_inputs.jsonl \
        --out results/unsloth_grpo/rg_analysis \
        --base results/base/rg_analysis --compare-out results/unsloth_grpo/rg_compare_vs_base.md

Headline numbers are macro averages over tasks (every task counts the same), in percent.
"mean score" uses Reasoning Gym's own score (some tasks give partial credit); "solved" means score 1.0.
"""

import argparse
import csv
import json
import random
import statistics
from collections import defaultdict
from pathlib import Path


def pct(x: float) -> float:
    return round(100 * x, 1)


def features(row: dict, max_out: int, inputs: list[dict]) -> dict:
    # Rollouts carry no item metadata, only _ng_task_index = the item's line number in the input file.
    idx = row.get("_ng_task_index")
    src = inputs[idx] if inputs and idx is not None else row
    resp = row.get("response") or {}
    text = ""
    for item in resp.get("output") or []:
        if item.get("type") != "message":
            continue
        c = item.get("content")
        text += c if isinstance(c, str) else "".join(p.get("text", "") for p in c or [] if p.get("type") == "output_text")
    out_tok = (resp.get("usage") or {}).get("output_tokens")
    truncated = bool(resp.get("status") == "incomplete" or resp.get("incomplete_details")
                     or (out_tok is not None and out_tok >= max_out - 8))
    meta = src.get("metadata") or {}
    task = meta.get("source_dataset") or row.get("task_name")
    if row.get("task_name") not in (None, task):
        raise SystemExit(f"--inputs does not match the rollouts: row {idx} is {task}, rollout says {row['task_name']}")
    score = float(row.get("score", row.get("reward", 0.0)) or 0.0)
    return {
        "task": task,
        "group": meta.get("eval_group", "trained"),
        # the line number is the identity: some tasks repeat source_index within one generated file
        "item": f"{task}:{idx if idx is not None else meta.get('source_index')}",
        "score": score,
        "solved": int(score >= 0.999),
        "truncated": int(truncated),
        "no_answer_tag": int("<answer>" not in text),
        "out_tokens": out_tok if out_tok is not None else "",
    }


def macro(tasks: list[dict], key: str) -> float:
    return round(statistics.mean(t[key] for t in tasks), 1) if tasks else 0.0


def analyse(rows: list[dict]) -> tuple[dict, list[dict], list[dict]]:
    by_item: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_item[r["item"]].append(r)
    items = []
    for key, rs in by_item.items():
        items.append({"item": key, "task": rs[0]["task"], "group": rs[0]["group"], "repeats": len(rs),
                      "mean_score": round(statistics.mean(r["score"] for r in rs), 4),
                      "solve_rate": round(statistics.mean(r["solved"] for r in rs), 4)})
    by_task: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_task[r["task"]].append(r)
    tasks = []
    for task, rs in by_task.items():
        its = [i for i in items if i["task"] == task]
        toks = [r["out_tokens"] for r in rs if r["out_tokens"] != ""]
        tasks.append({
            "task": task, "group": rs[0]["group"], "items": len(its), "rollouts": len(rs),
            "mean_score_pct": pct(statistics.mean(r["score"] for r in rs)),
            "solved_pct": pct(statistics.mean(r["solved"] for r in rs)),
            "items_always_solved": sum(i["solve_rate"] == 1 for i in its),
            "items_sometimes_solved": sum(0 < i["solve_rate"] < 1 for i in its),
            "items_never_solved": sum(i["solve_rate"] == 0 for i in its),
            "truncated_pct": pct(statistics.mean(r["truncated"] for r in rs)),
            "no_answer_tag_pct": pct(statistics.mean(r["no_answer_tag"] for r in rs)),
            "median_out_tokens": int(statistics.median(toks)) if toks else "",
        })
    tasks.sort(key=lambda t: (t["group"] != "trained", t["mean_score_pct"]))
    groups = {}
    for g in ["all"] + sorted({t["group"] for t in tasks}, reverse=True):
        ts = [t for t in tasks if g == "all" or t["group"] == g]
        groups[g] = {"tasks": len(ts), "rollouts": sum(t["rollouts"] for t in ts),
                     "mean_score_pct": macro(ts, "mean_score_pct"), "solved_pct": macro(ts, "solved_pct"),
                     "truncated_pct": macro(ts, "truncated_pct"), "no_answer_tag_pct": macro(ts, "no_answer_tag_pct")}
    repeats = sorted({i["repeats"] for i in items})
    summary = {"artifact": {"rollouts": len(rows), "items": len(items), "tasks": len(tasks), "repeats_per_item": repeats},
               "groups": groups, "per_task": {t["task"]: t for t in tasks}}
    return summary, tasks, items


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def report(summary: dict, tasks: list[dict], title: str) -> str:
    a = summary["artifact"]
    L = [f"# Reasoning Gym — {title}\n",
         f"{a['rollouts']} rollouts: {a['tasks']} tasks, {a['items']} items, repeats per item {a['repeats_per_item']}. "
         "Group numbers are macro averages over tasks.\n",
         "| group | tasks | mean score % | solved % | truncated % | no `<answer>` tag % |\n|---|---|---|---|---|---|"]
    for g, v in summary["groups"].items():
        L.append(f"| {g} | {v['tasks']} | {v['mean_score_pct']} | {v['solved_pct']} | {v['truncated_pct']} | {v['no_answer_tag_pct']} |")
    L.append("\n`trained` = tasks that step 3 can put in the GRPO mix; `held_out` = tasks never trained on.\n")
    L.append("## Per task\n")
    L.append("| task | group | mean score % | solved % | items always / sometimes / never solved | truncated % | no tag % | median output tokens |")
    L.append("|---|---|---|---|---|---|---|---|")
    for t in tasks:
        L.append(f"| {t['task']} | {t['group']} | {t['mean_score_pct']} | {t['solved_pct']} | "
                 f"{t['items_always_solved']} / {t['items_sometimes_solved']} / {t['items_never_solved']} | "
                 f"{t['truncated_pct']} | {t['no_answer_tag_pct']} | {t['median_out_tokens']} |")
    L.append("\n\"Sometimes solved\" items are where GRPO has signal: a group of samples holds both passes and fails.")
    return "\n".join(L) + "\n"


def bootstrap(diffs: list[float], n: int = 5000, seed: int = 0) -> tuple[float, float, float]:
    rng = random.Random(seed)
    means = sorted(statistics.mean(rng.choices(diffs, k=len(diffs))) for _ in range(n))
    return 100 * statistics.mean(diffs), 100 * means[int(0.025 * n)], 100 * means[int(0.975 * n)]


def compare(base_dir: Path, cand_dir: Path, title: str) -> str:
    def load(d: Path):
        return (json.loads((d / "summary.json").read_text()),
                {r["item"]: r for r in csv.DictReader(open(d / "per_item.csv"))})
    sb, ib = load(base_dir)
    sc, ic = load(cand_dir)
    shared = sorted(set(ib) & set(ic))
    L = [f"# Reasoning Gym — base vs {title}\n",
         f"{len(shared)} items are in both runs (base {len(ib)}, candidate {len(ic)}). Δ is candidate − base in "
         "points of mean score, with a paired bootstrap 95% interval over items.\n",
         "| group | items | base % | candidate % | Δ | 95% interval | verdict |\n|---|---|---|---|---|---|---|"]

    def line(name: str, ids: list[str]) -> str:
        b = 100 * statistics.mean(float(ib[i]["mean_score"]) for i in ids)
        c = 100 * statistics.mean(float(ic[i]["mean_score"]) for i in ids)
        d, lo, hi = bootstrap([float(ic[i]["mean_score"]) - float(ib[i]["mean_score"]) for i in ids])
        verdict = "better" if lo > 0 else "worse" if hi < 0 else "no clear change"
        return f"| {name} | {len(ids)} | {b:.1f} | {c:.1f} | {d:+.1f} | [{lo:+.1f}, {hi:+.1f}] | {verdict} |"

    for g in ["all"] + sorted({ib[i]["group"] for i in shared}, reverse=True):
        L.append(line(g, [i for i in shared if g == "all" or ib[i]["group"] == g]))
    L.append("\nGroup rows here average over items; with equal items per task this equals the macro average.\n")
    L.append("## Per task\n")
    L.append("| task | items | base % | candidate % | Δ | 95% interval | verdict |\n|---|---|---|---|---|---|---|")
    for g in sorted({ib[i]["group"] for i in shared}, reverse=True):
        for task in sorted({ib[i]["task"] for i in shared if ib[i]["group"] == g}):
            L.append(line(f"{task} ({g})", [i for i in shared if ib[i]["task"] == task]))
    L.append("\n## Truncation and answer format (macro over tasks)\n")
    L.append("| group | truncated % base → candidate | no `<answer>` tag % base → candidate |\n|---|---|---|")
    for g, v in sb["groups"].items():
        w = sc["groups"].get(g)
        if w:
            L.append(f"| {g} | {v['truncated_pct']} → {w['truncated_pct']} | {v['no_answer_tag_pct']} → {w['no_answer_tag_pct']} |")
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollouts", type=Path, required=True)
    ap.add_argument("--inputs", type=Path, help="the item file the run used (rg_inputs.jsonl)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--title", default="run")
    ap.add_argument("--max-output-tokens", type=int, default=12288)
    ap.add_argument("--base", type=Path, help="rg_analysis directory of the run to compare against")
    ap.add_argument("--compare-out", type=Path)
    a = ap.parse_args()

    inputs = [json.loads(l) for l in open(a.inputs) if l.strip()] if a.inputs else []
    with open(a.rollouts) as f:
        rows = [features(json.loads(l), a.max_output_tokens, inputs) for l in f if l.strip()]
    summary, tasks, items = analyse(rows)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2))
    write_csv(a.out / "per_task.csv", tasks)
    write_csv(a.out / "per_item.csv", items)
    write_csv(a.out / "per_rollout.csv", rows)
    (a.out / "report.md").write_text(report(summary, tasks, a.title))
    print(f"wrote {a.out}/report.md  (all tasks: mean score {summary['groups']['all']['mean_score_pct']}%)")
    if a.base:
        out = a.compare_out or a.out / "compare_vs_base.md"
        out.write_text(compare(a.base, a.out, a.title))
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
