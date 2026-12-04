#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Report on Lab Escape rollouts: first-try accuracy, correction rate after feedback, and which
slips the model makes. Give --baseline to put a run next to an earlier one (before / after training).

    python analysis/lab_escape_report.py --rollouts results/base/lab_play.jsonl --out results/base/lab_play_report.md
    python analysis/lab_escape_report.py --rollouts after.jsonl --baseline before.jsonl --out compare.md

It reads both kinds of rollout and says which it found:
  whole episodes (lab_escape_gymnasium_agent): `info.doors` holds every dial entry of the episode
  one decision   (lab_escape_simple_agent):    `outcome`, `slip`, `attempt`, `state_kind` per row
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def pct(n: float, d: float) -> str:
    return f"{100 * n / d:.1f}% ({int(n)}/{int(d)})" if d else "n/a"


def summarise(rows: list[dict]) -> dict:
    s = {"rollouts": len(rows), "mode": "episodes" if rows and "doors" in (rows[0].get("info") or {}) else "decisions"}
    slips, by_steps = Counter(), defaultdict(lambda: [0, 0])
    if s["mode"] == "episodes":
        doors = [d for r in rows for d in r["info"]["doors"]]
        attempted = [d for d in doors if d["tries"]]
        first_wrong_alive = [d for d in attempted if d["entries"][0]["outcome"] in ("low", "high")]
        for d in attempted:
            by_steps[d["steps"]][0] += d["entries"][0]["outcome"] == "correct"
            by_steps[d["steps"]][1] += 1
            slips.update(e["slip"] for e in d["entries"] if e["slip"])
        s |= {
            "score": sum(r["info"]["norm_score"] for r in rows) / max(1, len(rows)),
            "won": (sum(r["info"]["won"] for r in rows), len(rows)),
            "doors_attempted": (len(attempted), len(doors)),
            "first_try": (sum(d["entries"][0]["outcome"] == "correct" for d in attempted), len(attempted)),
            "corrected": (sum(d["solved"] for d in first_wrong_alive), len(first_wrong_alive)),
            "fatal": (sum(d["fatal"] for d in attempted), len(attempted)),
            "rejected": (sum(r["info"]["rejected_commands"] for r in rows), sum(r["info"]["step_count"] for r in rows)),
            "help_used": (sum(r["info"]["help_used"] for r in rows), len(rows)),
        }
    else:
        dial = [r for r in rows if str(r.get("outcome", "")).startswith("dial_")]
        first = [r for r in dial if r.get("attempt") == 1]
        later = [r for r in dial if (r.get("attempt") or 0) > 1]
        other = [r for r in rows if not str(r.get("outcome", "")).startswith("dial_")]
        slips.update(r["slip"] for r in dial if r.get("slip"))
        for r in first:
            steps = (r.get("metadata") or {}).get("steps") or (r.get("game") or {}).get("steps")
            by_steps[steps][0] += r["outcome"] == "dial_correct"
            by_steps[steps][1] += 1
        by_task = defaultdict(list)
        for r in rows:
            by_task[r.get("_ng_task_index")].append(r["reward"])
        s |= {
            "score": sum(r["reward"] for r in rows) / max(1, len(rows)),
            "first_try": (sum(r["outcome"] == "dial_correct" for r in first), len(first)),
            "corrected": (sum(r["outcome"] == "dial_correct" for r in later), len(later)),
            "fatal": (sum(r["outcome"] == "dial_fatal" for r in dial), len(dial)),
            "rejected": (sum(r.get("outcome") == "rejected" for r in rows), len(rows)),
            "useful": (sum(r.get("outcome") == "useful" for r in other), len(other)),
            "informative": (sum(len(set(v)) > 1 for v in by_task.values()), len(by_task)),
            "by_state": {k: (sum(r["reward"] for r in rows if r.get("state_kind") == k), sum(r.get("state_kind") == k for r in rows))
                         for k in sorted({r.get("state_kind") or "?" for r in rows})},
        }
    s["slips"], s["by_steps"] = dict(slips), {k: tuple(v) for k, v in sorted(by_steps.items(), key=lambda kv: str(kv[0]))}
    return s


ROWS = [
    ("score", "mean reward (0-1)"),
    ("won", "episodes won"),
    ("doors_attempted", "doors with at least one dial entry"),
    ("first_try", "first-try accuracy (first dial entry correct)"),
    ("corrected", "correction rate (door opened after a wrong entry and its feedback)"),
    ("fatal", "fatal entries (far too high, or a third wrong one)"),
    ("rejected", "commands the game did not understand"),
    ("help_used", "episodes that read `help`"),
    ("useful", "useful commands among those that are not dial entries"),
    ("informative", "prompts with reward variance across repeats (what GRPO learns from)"),
]


def cell(v) -> str:
    return "" if v is None else (f"{v:.3f}" if isinstance(v, float) else pct(*v))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rollouts", type=Path, required=True)
    ap.add_argument("--baseline", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    load = lambda p: [json.loads(l) for l in open(p) if l.strip()]  # noqa: E731
    run = summarise(load(a.rollouts))
    base = summarise(load(a.baseline)) if a.baseline else None
    if base and base["mode"] != run["mode"]:
        raise SystemExit("--baseline and --rollouts must be the same kind of rollout")

    head = "| metric | " + ("before | after |" if base else "value |")
    L = [f"# Lab Escape report ({run['mode'].replace('decisions', 'one decision per rollout').replace('episodes', 'whole episodes')})\n",
         f"{run['rollouts']} rollouts" + (f" (baseline: {base['rollouts']})" if base else "") + ".\n", head, "|---|---|" + ("---|" if base else "")]
    for key, name in ROWS:
        if key in run:
            L.append(f"| {name} | " + (f"{cell(base.get(key))} | " if base else "") + f"{cell(run[key])} |")
    L += ["", "## Slips: which mistake each wrong dial entry was", "",
          "| slip | " + ("before | after |" if base else "entries |"), "|---|---|" + ("---|" if base else "")]
    names = sorted(set(run["slips"]) | set(base["slips"] if base else {}), key=lambda n: (n == "other", n))
    for n in names:
        L.append(f"| {n} | " + (f"{base['slips'].get(n, 0)} | " if base else "") + f"{run['slips'].get(n, 0)} |")
    if not names:
        L.append("| (no wrong entries) | |" + (" |" if base else ""))
    L += ["", "`other` is a wrong value that no single known slip produces (two slips at once, arithmetic, or a guess).", "",
          "## First-try accuracy by number of steps", "", "| steps | " + ("before | after |" if base else "first-try accuracy |"),
          "|---|---|" + ("---|" if base else "")]
    for k in sorted(set(run["by_steps"]) | set(base["by_steps"] if base else {}), key=str):
        L.append(f"| {k} | " + (f"{cell(base['by_steps'].get(k))} | " if base else "") + f"{cell(run['by_steps'].get(k))} |")
    if "by_state" in run:
        L += ["", "## Mean reward by kind of state", "", "| state | " + ("before | after |" if base else "mean reward (rollouts) |"),
              "|---|---|" + ("---|" if base else "")]
        fmt = lambda v: "" if not v or not v[1] else f"{v[0] / v[1]:.3f} ({v[1]})"  # noqa: E731
        for k in run["by_state"]:
            L.append(f"| {k} | " + (f"{fmt(base['by_state'].get(k))} | " if base else "") + f"{fmt(run['by_state'][k])} |")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
