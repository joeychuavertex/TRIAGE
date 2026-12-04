#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Post-hoc: one capability weight over TALES and GPQA failures together.

This did NOT set any training mix. The plan that was run comes from analysis/capability_map.py, which scores
GPQA failures only. This script computes the three-term weight the report gives as the extension to TALES:

    w_k = sum_f (1 - s_f) a_fk  +  sum_{f,l} (1 - s_f) p_fl t_l b_lk  +  lambda g_k

measured from the step-2 analyses:
    s_f    normalised score on TALES framework f
    p_fl   share of the failed episodes in f that carry failure label l
    t_l    share of the failed episodes with label l that are in a game whose score differs between repeats.
           GRPO learns from reward differences within a group, so a failure in a game the model always plays
           the same way gives it nothing.
    g_k    share of the pass@1 points lost on GPQA Diamond that belong to capability k

judgement calls, each with its reason below:
    a_fk   how strongly framework f exercises capability k (0, 0.5 or 1)
    b_lk   share of failure label l attributed to capability k (each label sums to 1)
    lambda set so that the GPQA term carries the same total weight as the two TALES terms

The script also redraws every judgement call at random to show which parts of the ranking depend on them.

    python analysis/capability_weights.py --tales results/base/tales_analysis \
        --gpqa results/base/analysis/summary.json --out results/base/plan
"""

import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path

CAPS = {
    "derivation": "Carry a multi-step plan or derivation through reliably",
    "knowledge": "Domain knowledge",
    "answer_match": "Final answer matches the reasoning",
    "budget": "Finish within the token budget",
    "valid_command": "Issue a command the game accepts, and change it after a rejection",
    "first_progress": "Find the first scoring action in an unfamiliar game",
}

# a_fk. Unlisted pairs are 0.
A = {
    "textworld": {"derivation": 1.0, "valid_command": 0.5, "first_progress": 0.5},  # multi-step quests, small verb set
    "textworld_express": {"derivation": 0.5, "valid_command": 0.5, "first_progress": 0.5},  # short tasks, small verb set
    "alfworld": {"derivation": 1.0, "valid_command": 1.0, "first_progress": 1.0},  # strict command templates; score only on completion
    "scienceworld": {"derivation": 1.0, "knowledge": 0.5, "valid_command": 1.0, "first_progress": 0.5},  # long procedures, science facts, strict templates
    "jericho": {"derivation": 1.0, "budget": 0.5, "valid_command": 1.0, "first_progress": 1.0},  # open parser, sparse score, long histories
}

# b_lk
B = {
    "lost": {"derivation": 1.0},  # a wrong step ended the game
    "partial_progress": {"derivation": 1.0},  # scored, then did not finish the plan
    "no_progress": {"first_progress": 0.5, "valid_command": 0.5},  # never scored: wrong place to look, or commands not accepted
    "stuck_loop": {"valid_command": 0.5, "first_progress": 0.5},  # repeats an action: a rejected one, or one that leads nowhere
    "context_overflow": {"budget": 1.0},
}

# GPQA failure labels of analysis/analyze_gpqa.py -> capability, as in analysis/capability_map.py
GPQA = {
    "UK_unstable": "derivation",
    "KG_confident": "knowledge",
    "KG_diffuse": "knowledge",
    "BI_mismatch": "answer_match",
    "BI_format": "budget",
    "BI_truncated": "budget",
}


def measure(tales: Path, gpqa: Path) -> dict:
    eps = list(csv.DictReader((tales / "per_episode.csv").open()))
    varies = {(g["framework"], g["game"]): float(g["score_spread"]) > 0 for g in csv.DictReader((tales / "per_game.csv").open())}
    summary = json.loads((tales / "summary.json").read_text())
    s = {f: v["score_pct"] / 100 for f, v in summary["per_framework"].items()}
    failed = [e for e in eps if e["won"] != "True"]
    n_f = Counter(e["framework"] for e in failed)
    n_fl = Counter((e["framework"], e["label"]) for e in failed)
    p = {f: {l: n_fl[(f, l)] / n_f[f] for l in B} for f in s}
    n_l = Counter(e["label"] for e in failed)
    t = {l: sum(varies[(e["framework"], e["game"])] for e in failed if e["label"] == l) / n_l[l] for l in B if n_l[l]}
    head = json.loads(gpqa.read_text())["headroom_pass@1_pts_if_class_fixed"]
    g = dict.fromkeys(CAPS, 0.0)
    for label, k in GPQA.items():
        g[k] += head.get(label, 0.0) / sum(head.values())
    return {"s": s, "p": p, "t": t, "g": g, "failed_episodes": dict(n_f), "label_episodes": dict(n_l)}


def weights(m: dict, a: dict, b: dict, lam_scale: float = 1.0) -> dict:
    t1, t2 = dict.fromkeys(CAPS, 0.0), dict.fromkeys(CAPS, 0.0)
    for f, s in m["s"].items():
        for k, v in a[f].items():
            t1[k] += (1 - s) * v
        for l, share in m["p"][f].items():
            for k, v in b[l].items():
                t2[k] += (1 - s) * share * m["t"].get(l, 0.0) * v
    lam = lam_scale * (sum(t1.values()) + sum(t2.values()))  # sum_k g_k = 1, so the GPQA term totals lam
    t3 = {k: lam * m["g"][k] for k in CAPS}
    w = {k: t1[k] + t2[k] + t3[k] for k in CAPS}
    return {"term1": t1, "term2": t2, "term3": t3, "w": w, "lambda": lam}


def redraw(table: dict, rng: random.Random, renorm: bool) -> dict:
    out = {}
    for row, cells in table.items():
        new = {k: v * rng.uniform(0.5, 1.5) for k, v in cells.items()}
        total = sum(new.values())
        out[row] = {k: v / total for k, v in new.items()} if renorm else new
    return out


def sensitivity(m: dict, draws: int, seed: int) -> dict:
    """Scale every a and b entry by a factor in [0.5, 1.5] and lambda by one in [0.5, 2]; count the ranks."""
    rng = random.Random(seed)
    first, top2, top3 = Counter(), Counter(), Counter()
    for _ in range(draws):
        w = weights(m, redraw(A, rng, False), redraw(B, rng, True), rng.uniform(0.5, 2.0))["w"]
        order = sorted(w, key=lambda k: -w[k])
        first[order[0]] += 1
        top2.update(order[:2])
        top3.update(order[:3])
    return {k: {"first_pct": 100 * first[k] / draws, "top2_pct": 100 * top2[k] / draws, "top3_pct": 100 * top3[k] / draws} for k in CAPS}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tales", type=Path, required=True, help="folder written by analysis/analyze_tales.py")
    ap.add_argument("--gpqa", type=Path, required=True, help="summary.json written by analysis/analyze_gpqa.py")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--draws", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    m = measure(a.tales, a.gpqa)
    r = weights(m, A, B)
    sens = sensitivity(m, a.draws, a.seed)
    total = sum(r["w"].values())
    order = sorted(CAPS, key=lambda k: -r["w"][k])

    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "capability_weights.json").write_text(json.dumps(
        {"note": "post-hoc; did not set any training mix", "measured": m, "a": A, "b": B, **r,
         "share": {k: r["w"][k] / total for k in CAPS}, "sensitivity": sens}, indent=2))

    L = ["# Capability weight over TALES and GPQA (post-hoc)\n", "This weight did not set any training mix.\n",
         "| framework | s_f | failed episodes | " + " | ".join(B) + " |", "|---|---|---|" + "---|" * len(B)]
    for f, s in m["s"].items():
        L.append(f"| {f} | {s:.3f} | {m['failed_episodes'][f]} | " + " | ".join(f"{m['p'][f][l]:.3f}" for l in B) + " |")
    L.append("| **t_l** | | | " + " | ".join(f"{m['t'].get(l, 0):.3f}" for l in B) + " |")
    L += ["", f"lambda = {r['lambda']:.3f}", "",
          "| rank | capability | term 1 | term 2 | term 3 | w_k | share % | first % | top two % | top three % |", "|---|---|---|---|---|---|---|---|---|---|"]
    for i, k in enumerate(order, 1):
        L.append(f"| {i} | {CAPS[k]} | {r['term1'][k]:.2f} | {r['term2'][k]:.2f} | {r['term3'][k]:.2f} | {r['w'][k]:.2f} | "
                 f"{100 * r['w'][k] / total:.1f} | {sens[k]['first_pct']:.1f} | {sens[k]['top2_pct']:.1f} | {sens[k]['top3_pct']:.1f} |")
    L.append(f"\nRank columns: share of {a.draws} random redraws of a, b and lambda in which the capability holds that rank.")
    (a.out / "capability_weights.md").write_text("\n".join(L) + "\n")
    print((a.out / "capability_weights.md").read_text())


if __name__ == "__main__":
    main()
