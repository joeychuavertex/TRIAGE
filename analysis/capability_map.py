#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Step 3: turn failure analysis into a ranked list of capabilities and a training plan.

The rule we apply (and teach): only train with RL what RL on verifiable games
can actually move. A capability earns training budget in proportion to

    priority = recoverable pass@1 points  ×  trainability by verifiable RL

- recoverable points come from step 2 (headroom per failure label)
- trainability is a judgement call encoded below, with the reason written next to it

Outputs plan.json, consumed by scripts/04b_reasoning_gym_data.sh and scripts/build_mix.py,
and plan.md for humans.

    python analysis/capability_map.py --summary results/base/analysis/summary.json --out results/base/plan
"""

import argparse
import json
import math
from pathlib import Path

CAPABILITIES = [
    {
        "id": "C1_budgeted_commitment",
        "name": "Reason within a token budget and always commit to an answer",
        "labels": ["BI_truncated", "BI_format"],
        "trainability": 1.0,
        "why_trainable": "Directly rewardable: a truncated or unparsable reply scores 0 under a fixed max length, "
        "so GRPO advantages push toward shorter chains that still finish.",
        "envs": ["chain_and_choose"],
        "knobs": "policy.max_total_sequence_length below GPQA's p90 correct length; overlong_filtering=false",
    },
    {
        "id": "C2_multistep_derivation_reliability",
        "name": "Carry every step of a multi-step derivation and check it against the options",
        "labels": ["UK_unstable"],
        "trainability": 0.8,
        "why_trainable": "Sometimes-pass means the model *can* solve the task, so the knowledge is there; RL with many "
        "samples per prompt (GRPO groups) reinforces the successful path. Bounded below 1.0 because some instability "
        "is knowledge-limited, not procedural.",
        "envs": ["chain_and_choose", "reasoning_gym:quant", "reasoning_gym:logic"],
        "knobs": "num_generations_per_prompt >= 16 so each group has both passes and fails",
    },
    {
        "id": "C3_answer_consistency",
        "name": "Final answer line matches the option the reasoning concluded",
        "labels": ["BI_mismatch"],
        "trainability": 1.0,
        "why_trainable": "Same strict 'Answer: X' contract as GPQA's grader; mismatches get 0 reward.",
        "envs": ["chain_and_choose"],
        "knobs": "use the GPQA prompt header verbatim in training prompts",
    },
    {
        "id": "C4_domain_knowledge",
        "name": "Graduate-level domain facts (e.g. named reactions, spectroscopy, particle physics)",
        "labels": ["KG_confident", "KG_diffuse"],
        "trainability": 0.1,
        "why_trainable": "Never-pass tasks give GRPO a zero-variance group (all rewards 0) -> zero advantage -> no "
        "gradient. Games cannot inject facts. Use domain SFT / continued pretraining / retrieval instead, and first "
        "audit KG_confident items for answer-key issues (TI).",
        "envs": [],
        "knobs": "out of scope for this GRPO run; see TUTORIAL step 3",
    },
]

REASONING_GYM_GROUPS = {
    # multi-step quantitative chains (physics/chem calculation analogues)
    "quant": ["decimal_arithmetic", "power_function", "complex_arithmetic", "simple_integration", "polynomial_equations"],
    # constraint elimination / consistency checking (option elimination analogue)
    "logic": ["knights_knaves", "zebra_puzzles", "propositional_logic", "syllogism"],
    # 3D state tracking (stereochemistry / geometry analogue)
    "spatial": ["color_cube_rotation"],
}


def letter_bias(summary: dict) -> float:
    """Chi-square statistic of predicted letters vs gold letters (3 dof)."""
    ld = summary["letter_distribution"]
    pred, gold = ld["predicted"], ld["gold"]
    n_pred = sum(pred.get(l, 0) for l in "ABCD")
    n_gold = sum(gold.values())
    chi = 0.0
    for l in "ABCD":
        exp = gold.get(l, 0) / n_gold * n_pred
        if exp:
            chi += (pred.get(l, 0) - exp) ** 2 / exp
    return chi


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--total-train-rows", type=int, default=12000)
    a = ap.parse_args()
    s = json.loads(a.summary.read_text())
    head = s["headroom_pass@1_pts_if_class_fixed"]

    ranked = []
    for c in CAPABILITIES:
        pts = sum(head.get(l, 0.0) for l in c["labels"])
        ranked.append({**c, "recoverable_pts_upper_bound": round(pts, 2), "priority": round(pts * c["trainability"], 2)})
    ranked.sort(key=lambda c: -c["priority"])

    # Budget split across environments, proportional to priority of the capabilities they serve.
    env_weight: dict[str, float] = {}
    for c in ranked:
        if not c["envs"] or c["priority"] <= 0:
            continue
        share = c["priority"] / len(c["envs"])
        for e in c["envs"]:
            env_weight[e] = env_weight.get(e, 0.0) + share
    # spatial reasoning is a small, fixed slice (stereochemistry analogue) when chemistry is weak
    chem = s.get("per_domain", {}).get("Chemistry")
    if chem and chem["pass@1_pct"] < s["metrics"]["pass@1_pct"]:
        env_weight["reasoning_gym:spatial"] = 0.05 * sum(env_weight.values())
    total = sum(env_weight.values()) or 1.0
    mix = {e: round(w / total, 3) for e, w in sorted(env_weight.items(), key=lambda kv: -kv[1])}

    rows = {e: int(round(w * a.total_train_rows)) for e, w in mix.items()}
    rg_tasks = {}
    for e, n in rows.items():
        if e.startswith("reasoning_gym:"):
            group = REASONING_GYM_GROUPS[e.split(":")[1]]
            for t in group:
                rg_tasks[t] = rg_tasks.get(t, 0) + max(50, n // len(group))

    p90 = (s.get("median_out_tokens") or {}).get("p90_correct") or 12000
    # Budget the policy below GPQA's long tail so truncation is felt during training, but leave room to finish.
    seq_len = int(min(16384, max(8192, 4096 * math.ceil(0.75 * p90 / 4096))))

    plan = {
        "source_summary": str(a.summary),
        "baseline": s["metrics"],
        "capabilities_ranked": ranked,
        "letter_bias_chi2_3dof": round(letter_bias(s), 2),
        "letter_bias_note": "chi2 > 7.8 (p<0.05): model over-picks some letters; chain_and_choose shuffles gold uniformly",
        "env_mix": mix,
        "rows_per_env": rows,
        "chain_and_choose": {"rows": rows.get("chain_and_choose", 0), "min_steps": 2, "max_steps": 6},
        "reasoning_gym_tasks": rg_tasks,
        "grpo": {
            "max_total_sequence_length": seq_len,
            "num_generations_per_prompt": 16,
            "num_prompts_per_step": 64,
            "overlong_filtering": False,
        },
        "not_addressed_by_this_run": [c["id"] for c in ranked if c["trainability"] < 0.3],
    }
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "plan.json").write_text(json.dumps(plan, indent=2))

    L = ["# Step 3 — capabilities to improve\n", f"Baseline pass@1: {s['metrics']['pass@1_pct']}%\n"]
    L.append("| rank | capability | evidence (labels) | recoverable pts (upper bound) | RL-trainability | priority |")
    L.append("|---|---|---|---|---|---|")
    for i, c in enumerate(ranked, 1):
        L.append(f"| {i} | {c['name']} | {', '.join(c['labels'])} | {c['recoverable_pts_upper_bound']} | {c['trainability']} | {c['priority']} |")
    L.append("\n## Why each trainability score\n")
    for c in ranked:
        L.append(f"- **{c['id']}** — {c['why_trainable']}")
    L.append("\n## Resulting training mix\n")
    L.append("| environment | share | rows |\n|---|---|---|")
    for e, w in mix.items():
        L.append(f"| {e} | {w} | {rows[e]} |")
    L.append(f"\nReasoning Gym tasks: {', '.join(f'{k} ({v})' for k, v in rg_tasks.items())}")
    L.append(f"\nGRPO sequence budget: {seq_len} tokens (GPQA p90 correct length = {p90}).")
    L.append(f"\nLetter-bias chi² = {plan['letter_bias_chi2_3dof']} — {plan['letter_bias_note']}")
    L.append(f"\nNot addressed by RL here: {', '.join(plan['not_addressed_by_this_run']) or 'none'}")
    (a.out / "plan.md").write_text("\n".join(L) + "\n")
    print((a.out / "plan.md").read_text())


if __name__ == "__main__":
    main()
