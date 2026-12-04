#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Step 1b: score and failure report for TALES rollouts from NeMo Gym's `tales` server.

TALES scores an episode by the highest score it reached, as a fraction of the game's maximum. The benchmark
score is the mean over games, per framework and overall. scripts/patch_tales.py makes the server write that
fraction to `info.norm_score`; this script only reads it.

Usage
-----
    python analysis/analyze_tales.py \
        --rollouts results/base/tales.jsonl \
        --inputs   results/base/tales_materialized_inputs.jsonl \
        --out      results/base/tales_analysis

Outputs: report.md, summary.json, per_game.csv, per_episode.csv.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path

FRAMEWORKS = ["textworld", "textworld_express", "alfworld", "scienceworld", "jericho"]

LABELS = {
    "won": "finished the game with the full score",
    "lost": "the game ended the episode before a win (death, or a wrong action that fails the task)",
    "context_overflow": "the history outgrew the model's context: the last three turns or more are empty actions",
    "stuck_loop": "ran out of steps, and at least half of the actions repeat one of the two actions before them",
    "no_progress": "ran out of steps with a score of 0",
    "partial_progress": "ran out of steps with some score, without finishing",
}
FAILURE_LABELS = [k for k in LABELS if k != "won"]

# How each framework says "I did not understand that command" (or, for ALFWorld, "that did nothing").
_REJECTED = re.compile(
    r"^(nothing happens|no known action matches|unknown action|that's not a verb i recogni[sz]e|i beg your pardon|"
    r"you can't see any such thing|i don't know the word|i don't understand|you used the word .* in a way|"
    r"that sentence isn't one i recogni[sz]e|i only understood you as far as|you can't use multiple objects|"
    r"ambiguous request)",
    re.IGNORECASE,
)
FUNNEL = ["started", "acted", "scored", "half_way", "won"]


def load_jsonl(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def _text(content) -> str:
    if isinstance(content, list):
        return "".join(c.get("text") or "" for c in content if isinstance(c, dict))
    return content or ""


def replies(row: dict) -> list[str]:
    """The game's reply to each command, in order."""
    return [_text(i.get("content")).strip() for i in (row.get("response") or {}).get("output") or []
            if i.get("type") == "message" and i.get("role") == "user"]


def actions(row: dict) -> list[str]:
    """The text of each assistant turn, in order. A turn with only reasoning items counts as empty."""
    out, pending = [], None
    for item in (row.get("response") or {}).get("output") or []:
        kind, role = item.get("type"), item.get("role")
        if kind == "reasoning":
            pending = "" if pending is None else pending
        elif kind == "message" and role == "assistant":
            content = item.get("content")
            if isinstance(content, list):
                content = "".join(c.get("text") or "" for c in content if isinstance(c, dict))
            pending = (pending or "") + (content or "")
        elif kind == "message" and role == "user":
            if pending is not None:
                out.append(pending.strip())
            pending = None
    if pending is not None:
        out.append(pending.strip())
    return out


def episode_features(row: dict, meta: dict) -> dict:
    info = row.get("info") or {}
    usage = (row.get("response") or {}).get("usage") or {}
    acts = actions(row)
    steps = int(info.get("step_count") or len(acts))
    norm = info.get("norm_score")
    if norm is None:
        raise SystemExit("rollout has no info.norm_score: run scripts/patch_tales.py before collecting rollouts")
    repeats = sum(1 for i, a in enumerate(acts) if a and a.lower() in {x.lower() for x in acts[max(0, i - 2) : i]})
    empty = sum(1 for a in acts if not a)  # a thought that hit the per-step token cap, or a context overflow
    trailing_empty = next((i for i, a in enumerate(reversed(acts)) if a), len(acts))
    won = bool(info.get("won")) or norm >= 1.0
    game_replies = replies(row)
    rejected = sum(1 for r in game_replies if _REJECTED.match(r))
    f = {
        "framework": meta.get("framework", "unknown"),
        "game": meta.get("game", f"task_{row.get('_ng_task_index')}"),
        "repeat": row.get("_ng_rollout_index", 0),
        "norm_score": round(float(norm), 4),
        "won": won,
        "terminated": bool(row.get("terminated")),
        "steps": steps,
        "empty_actions": empty,
        "repeated_action_share": round(repeats / len(acts), 4) if acts else 0.0,
        "rejected_command_share": round(rejected / len(game_replies), 4) if game_replies else 0.0,
        "used_help": any(a.lower() == "help" for a in acts),
        "acted": any(acts),
        "output_tokens": int(usage.get("output_tokens") or 0),
        "output_tokens_per_step": round((usage.get("output_tokens") or 0) / max(steps, 1), 1),
    }
    if won:
        f["label"] = "won"
    elif f["terminated"]:
        f["label"] = "lost"
    elif trailing_empty >= 3:
        f["label"] = "context_overflow"
    elif f["repeated_action_share"] >= 0.5:
        f["label"] = "stuck_loop"
    elif norm <= 0:
        f["label"] = "no_progress"
    else:
        f["label"] = "partial_progress"
    return f


def analyze(rows: list[dict], inputs: list[dict]) -> tuple[dict, list[dict], list[dict]]:
    meta = {}
    for pos, r in enumerate(inputs):
        meta.setdefault(r.get("_ng_task_index", pos), r)
    eps = [episode_features(r, meta.get(r.get("_ng_task_index"), {})) for r in rows]

    by_game = defaultdict(list)
    for e in eps:
        by_game[(e["framework"], e["game"])].append(e)
    games = []
    for (fw, game), es in sorted(by_game.items(), key=lambda kv: (FRAMEWORKS.index(kv[0][0]) if kv[0][0] in FRAMEWORKS else 99, kv[0][1])):
        scores = [e["norm_score"] for e in es]
        wins = sum(e["won"] for e in es)
        games.append({
            "framework": fw,
            "game": game,
            "episodes": len(es),
            "mean_score": round(st.mean(scores), 4),
            "min_score": min(scores),
            "max_score": max(scores),
            "score_spread": round(max(scores) - min(scores), 4),
            "wins": wins,
            "bucket": "always" if wins == len(es) else ("sometimes" if wins else "never"),
            "modal_failure": (Counter(e["label"] for e in es if not e["won"]).most_common(1) or [("", 0)])[0][0],
        })

    def pct(x):
        return round(100 * x, 2)

    def block(gs, es):
        return {
            "games": len(gs),
            "episodes": len(es),
            "score_pct": pct(st.mean(g["mean_score"] for g in gs)),
            "best_of_k_score_pct": pct(st.mean(g["max_score"] for g in gs)),
            "win_rate_pct": pct(st.mean(e["won"] for e in es)),
            "always": sum(g["bucket"] == "always" for g in gs),
            "sometimes": sum(g["bucket"] == "sometimes" for g in gs),
            "never": sum(g["bucket"] == "never" for g in gs),
            "variable_score_games": sum(g["score_spread"] > 0 for g in gs),
            "median_steps": st.median(e["steps"] for e in es),
            "median_output_tokens_per_step": round(st.median(e["output_tokens_per_step"] for e in es), 1),
            "empty_action_pct": pct(sum(e["empty_actions"] for e in es) / max(1, sum(e["steps"] for e in es))),
            "repeated_command_pct": pct(st.mean(e["repeated_action_share"] for e in es)),
            "rejected_command_pct": pct(st.mean(e["rejected_command_share"] for e in es)),
            "episodes_using_help_pct": pct(st.mean(e["used_help"] for e in es)),
            "funnel": {
                "started": len(es),
                "acted": sum(e["acted"] for e in es),
                "scored": sum(e["acted"] and e["norm_score"] > 0 for e in es),
                "half_way": sum(e["acted"] and e["norm_score"] >= 0.5 for e in es),
                "won": sum(e["won"] for e in es),
            },
        }

    per_fw = {}
    for fw in [f for f in FRAMEWORKS if any(g["framework"] == f for g in games)]:
        per_fw[fw] = block([g for g in games if g["framework"] == fw], [e for e in eps if e["framework"] == fw])

    failed = [e for e in eps if not e["won"]]
    n_games = len(games)
    labels = {}
    for lab in FAILURE_LABELS:
        sel = [e for e in failed if e["label"] == lab]
        if not sel:
            continue
        # score points (0..100, mean over games) lost in these episodes: an upper bound on what fixing them is worth
        lost = defaultdict(float)
        for e in sel:
            lost[(e["framework"], e["game"])] += (1 - e["norm_score"]) / len(by_game[(e["framework"], e["game"])])
        labels[lab] = {
            "episodes": len(sel),
            "share_of_failures_pct": pct(len(sel) / len(failed)),
            "score_pts_if_fixed": pct(sum(lost.values()) / n_games),
            "by_framework": dict(Counter(e["framework"] for e in sel)),
        }

    summary = {
        "artifact": {"episodes": len(eps), "games": n_games, "repeats_per_game": dict(Counter(g["episodes"] for g in games))},
        "overall": block(games, eps),
        "per_framework": per_fw,
        "failure_labels": labels,
        "label_definitions": LABELS,
    }
    return summary, games, eps


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def write_report(s: dict, games: list[dict], out: Path, title: str) -> None:
    a, o = s["artifact"], s["overall"]
    L = [f"# TALES report — {title}", ""]
    L.append(f"{a['games']} games, {a['episodes']} episodes (episodes per game: {a['repeats_per_game']}).")
    L += ["", "## Scores", "",
          "The score is the highest score reached in an episode as a share of the game's maximum, averaged over "
          "repeats and then over games.", "",
          "| framework | games | score % | best-of-k score % | win rate % | always / sometimes / never won | games with score variance |",
          "|---|---|---|---|---|---|---|"]
    for name, b in list(s["per_framework"].items()) + [("**all**", o)]:
        L.append(f"| {name} | {b['games']} | {b['score_pct']} | {b['best_of_k_score_pct']} | {b['win_rate_pct']} | "
                 f"{b['always']} / {b['sometimes']} / {b['never']} | {b['variable_score_games']} |")
    L += ["", "## How episodes that did not win ended", "",
          "| label | meaning | episodes | % of failures | score pts if fixed (upper bound) | where |", "|---|---|---|---|---|---|"]
    for lab, v in sorted(s["failure_labels"].items(), key=lambda kv: -kv[1]["episodes"]):
        where = ", ".join(f"{k} {n}" for k, n in sorted(v["by_framework"].items(), key=lambda kv: -kv[1]))
        L.append(f"| `{lab}` | {LABELS[lab]} | {v['episodes']} | {v['share_of_failures_pct']} | {v['score_pts_if_fixed']} | {where} |")
    L += ["", "## Workflow funnel (episodes, and % of started)", "",
          "| framework | started | acted | scored (> 0) | half way (≥ 50%) | won |", "|---|---|---|---|---|---|"]
    for name, b in list(s["per_framework"].items()) + [("**all**", o)]:
        f = b["funnel"]
        L.append(f"| {name} | {f['started']} | " + " | ".join(
            f"{f[k]} ({round(100 * f[k] / max(1, f['started']), 1)}%)" for k in FUNNEL[1:]) + " |")
    L += ["", "## Effort and command quality", "",
          "Rejected: the game replied that it did not understand the command, or (ALFWorld) that nothing happened. "
          "Repeated: the command equals one of the two before it.", "",
          "| framework | median steps | median output tokens per step | rejected commands % | repeated commands % | "
          "empty commands % | episodes that use `help` % |", "|---|---|---|---|---|---|---|"]
    for name, b in list(s["per_framework"].items()) + [("**all**", o)]:
        L.append(f"| {name} | {b['median_steps']} | {b['median_output_tokens_per_step']} | {b['rejected_command_pct']} | "
                 f"{b['repeated_command_pct']} | {b['empty_action_pct']} | {b['episodes_using_help_pct']} |")
    L += ["", "## Games", "", "| framework | game | mean score | min | max | wins | usual failure |", "|---|---|---|---|---|---|---|"]
    for g in games:
        L.append(f"| {g['framework']} | {g['game']} | {g['mean_score']:.2f} | {g['min_score']:.2f} | {g['max_score']:.2f} | "
                 f"{g['wins']}/{g['episodes']} | {g['modal_failure']} |")
    (out / "report.md").write_text("\n".join(L) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rollouts", type=Path, required=True)
    ap.add_argument("--inputs", type=Path, required=True, help="tales_materialized_inputs.jsonl written by gym eval run")
    ap.add_argument("--title", default="TALES")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    summary, games, eps = analyze(load_jsonl(args.rollouts), load_jsonl(args.inputs))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    write_csv(args.out / "per_game.csv", games)
    write_csv(args.out / "per_episode.csv", eps)
    write_report(summary, games, args.out, args.title)
    o = summary["overall"]
    print(f"{o['games']} games, {o['episodes']} episodes: score {o['score_pct']}%, win rate {o['win_rate_pct']}%")
    print(f"report: {args.out / 'report.md'}")


if __name__ == "__main__":
    main()
