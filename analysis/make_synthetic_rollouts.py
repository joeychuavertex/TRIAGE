#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Make SYNTHETIC GPQA-shaped rollouts so the whole analysis pipeline can be run
(and taught) without a GPU.

!! These are simulated, not model outputs. !!
The task mix is calibrated so the "base" scenario lands near the published
Qwen3-8B thinking-mode GPQA Diamond score (62.0, Qwen3 Technical Report), with
GPQA Diamond's real domain sizes (physics 86, chemistry 93, biology 19). The
"after" scenario applies a hypothesis of what targeted GRPO could change
(fewer truncations / answer mismatches, more stable multi-step derivations,
knowledge gaps untouched). Use it to learn to read the reports — measure your
own numbers on Brev.

    python analysis/make_synthetic_rollouts.py --scenario base  --out sample_results/synthetic_base
    python analysis/make_synthetic_rollouts.py --scenario after --out sample_results/synthetic_after
"""

import argparse
import csv
import json
import random
from pathlib import Path

LETTERS = "ABCD"
MAX_OUT = 30000
DOMAINS = {"Physics": 86, "Chemistry": 93, "Biology": 19}
# archetype -> share per domain
MIX = {
    "Physics": {"easy": 0.52, "derivation": 0.30, "long_calc": 0.08, "k_conf": 0.04, "k_diff": 0.06},
    "Chemistry": {"easy": 0.38, "derivation": 0.30, "long_calc": 0.08, "k_conf": 0.10, "k_diff": 0.14},
    "Biology": {"easy": 0.55, "derivation": 0.15, "long_calc": 0.00, "k_conf": 0.12, "k_diff": 0.18},
}
SUBDOMAINS = {
    "Physics": ["Quantum Mechanics", "Electromagnetism and Photonics", "High-energy particle physics", "Astrophysics", "Relativistic Mechanics"],
    "Chemistry": ["Organic Chemistry", "Chemistry (general)", "Inorganic Chemistry", "Physical Chemistry"],
    "Biology": ["Molecular Biology", "Genetics"],
}


def archetype_params(arch: str, rng: random.Random, after: bool, nothink: bool = False) -> dict:
    if arch == "easy":
        p = dict(p=rng.uniform(0.85, 1.0), trunc=0.005, mismatch=0.01, tok=(2500, 6000))
    elif arch == "derivation":
        p = dict(p=rng.uniform(0.25, 0.90), trunc=0.07, mismatch=0.06, tok=(6000, 16000))
    elif arch == "long_calc":
        p = dict(p=rng.uniform(0.30, 0.70), trunc=0.40, mismatch=0.04, tok=(14000, 30000))
    elif arch == "k_conf":
        p = dict(p=0.0, trunc=0.01, mismatch=0.01, tok=(4000, 9000), conf=rng.uniform(0.8, 1.0))
    else:  # k_diff
        p = dict(p=rng.uniform(0.0, 0.08), trunc=0.03, mismatch=0.02, tok=(7000, 15000))
    if nothink:  # thinking disabled: short answers, no truncation, much weaker on derivations
        scale = {"easy": 0.75, "derivation": 0.35, "long_calc": 0.2, "k_conf": 1.0, "k_diff": 1.0}[arch]
        p["p"] *= scale
        p["trunc"], p["mismatch"], p["tok"] = 0.0, 0.0, (250, 1200)
        return p
    if after:  # hypothesis for what targeted GRPO changes
        if arch in ("derivation", "long_calc"):
            p["p"] = min(0.97, p["p"] + 0.09)
            p["trunc"] *= 0.5
            p["mismatch"] *= 0.5
            lo, hi = p["tok"]
            p["tok"] = (int(lo * 0.8), int(hi * 0.8))
        elif arch == "easy":
            p["mismatch"] *= 0.5
    return p


def think_text(rng, concluded, n_words, ruminate):
    filler = []
    for _ in range(max(3, n_words // 40)):
        filler.append(rng.choice([
            "Let me set up the relevant relation and track each factor.",
            "Applying the next step to the intermediate result.",
            "Check dimensions of the intermediate quantity.",
            "Compare this intermediate against the options.",
        ]))
        if rng.random() < ruminate:
            filler.append(rng.choice(["Wait, let me re-check that exponent.", "Hmm, alternatively the other pathway.", "But actually that sign looks off."]))
    if concluded:
        filler.append(f"So the answer is ({concluded}).")
    return " ".join(filler)


def make(scenario: str, seed: int, repeats: int, out: Path) -> None:
    after = scenario == "after"
    nothink = scenario == "nothink"
    task_rng = random.Random(seed)  # same tasks in both scenarios
    tasks = []
    for dom, n in DOMAINS.items():
        archs = list(MIX[dom])
        weights = [MIX[dom][a] for a in archs]
        for _ in range(n):
            tasks.append((dom, task_rng.choices(archs, weights)[0], task_rng.random(), task_rng.choice(SUBDOMAINS[dom])))
    task_rng.shuffle(tasks)

    out.mkdir(parents=True, exist_ok=True)
    rows, inputs, doms = [], [], []
    roll_rng = random.Random(seed + {"base": 0, "after": 1000, "nothink": 2000}[scenario])
    for ti, (dom, arch, u, sub) in enumerate(tasks):
        prng = random.Random(seed * 7919 + ti)  # task-specific, scenario-independent draws
        params = archetype_params(arch, prng, after, nothink)
        gold = LETTERS[int(u * 4) % 4]
        wrong = [l for l in LETTERS if l != gold]
        lure = prng.choice(wrong)  # the distractor this task's errors gravitate to
        tid = f"recSYN{ti:04d}"
        inputs.append({"_ng_task_index": ti, "task_id": tid, "expected_answer": gold})
        doms.append({"task_id": tid, "domain": dom, "subdomain": sub})
        for ri in range(repeats):
            correct = roll_rng.random() < params["p"]
            if correct:
                pred = gold
            elif arch == "k_conf" and roll_rng.random() < params["conf"]:
                pred = lure
            elif arch == "k_diff":
                pred = roll_rng.choice(wrong)
            else:
                pred = lure if roll_rng.random() < 0.6 else roll_rng.choice(wrong)
            lo, hi = params["tok"]
            toks = int(roll_rng.uniform(lo, hi) * (1.0 if correct else 1.25))
            truncated = (not correct) and roll_rng.random() < params["trunc"] / max(0.05, 1 - params["p"])
            mismatch = (not truncated) and (not correct) and roll_rng.random() < params["mismatch"] / max(0.05, 1 - params["p"])
            ruminate = 0.0 if nothink else (0.08 if correct else 0.22)
            if truncated:
                toks = MAX_OUT
                text = "<think>" + think_text(roll_rng, None, 600, ruminate) + " Wait, let me recheck the"
                status, incomplete, extracted, reward = "incomplete", {"reason": "max_output_tokens"}, None, 0.0
            else:
                toks = min(toks, MAX_OUT - 200)
                concluded = (pred if not mismatch else roll_rng.choice([l for l in LETTERS if l != pred]))
                body = think_text(roll_rng, concluded, 400, ruminate)
                text = (body if nothink else "<think>" + body + "</think>\n\nSummary of the derivation.") + "\n\nAnswer: " + pred
                status, incomplete, extracted = "completed", None, pred
                reward = 1.0 if pred == gold else 0.0
            rows.append({
                "responses_create_params": {"input": [{"role": "user", "content": f"[synthetic GPQA task {tid}]"}]},
                "response": {
                    "id": f"resp_{ti}_{ri}", "object": "response", "status": status, "incomplete_details": incomplete,
                    "output": [{"id": f"msg_{ti}_{ri}", "type": "message", "role": "assistant", "status": status,
                                "content": [{"type": "output_text", "text": text, "annotations": []}]}],
                    "usage": {"input_tokens": 320, "output_tokens": toks, "total_tokens": 320 + toks},
                },
                "reward": reward, "expected_answer": gold, "extracted_answer": extracted,
                "_ng_task_index": ti, "_ng_rollout_index": ri,
                "_synthetic_archetype": arch,
            })
    with open(out / "gpqa.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    with open(out / "gpqa_materialized_inputs.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in inputs)
    with open(out / "gpqa_domains.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["task_id", "domain", "subdomain"])
        w.writeheader()
        w.writerows(doms)
    (out / "SYNTHETIC_DATA_README.txt").write_text(
        "These rollouts are SIMULATED by analysis/make_synthetic_rollouts.py. They are not outputs of any model.\n"
    )
    print(f"{scenario}: {len(rows)} synthetic rollouts -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", choices=["base", "after", "nothink"], default="base")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--repeats", type=int, default=8)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    make(a.scenario, a.seed, a.repeats, a.out)
