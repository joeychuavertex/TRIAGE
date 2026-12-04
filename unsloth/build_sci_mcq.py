#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""A pool of science multiple-choice questions for GRPO that are NOT from GPQA.

    python unsloth/build_sci_mcq.py --gpqa results/base/gpqa_materialized_inputs.jsonl \
        results/base/gpqa_dev_materialized_inputs.jsonl --out data/sci_mcq/pool.jsonl

Why: the generated chain_and_choose questions are too easy for Qwen3-8B (scaling and units 90-100%), and a
question the model always gets right gives GRPO nothing. This pool is harder and closer to GPQA in form
(four options, the same prompt, the same `Answer: X` grading), from four places:

* JEEBench (JEE Advanced physics, chemistry and maths; single-answer questions only)
* MMLU science subjects (college and high-school physics, chemistry, biology and neighbours)
* MedMCQA training split, biochemistry and physiology only
* this repo's chain_and_choose generator: formula chains of 5 or 6 steps and unit conversions of 4 factors

JEEBench and MMLU are themselves benchmarks: a model trained on this pool must not be scored on them.
ChemBench is deliberately left out: its authors mark it as never to be used for training.
Any question whose text also opens a GPQA question (Diamond or the development set) is dropped.

Rows have the chain_and_choose shape (`expected_answer`, `metadata.generator` = the source), so the
chain_and_choose verifier scores them. Next: unsloth/prescreen_mcq.py keeps the questions the base model
gets right only some of the time.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

PROMPT = ("Answer the following multiple choice question. The last line of your response should be in the "
          "following format: 'Answer: A/B/C/D' (e.g. 'Answer: A').\n\n")  # = Gym's eval/aai/mcq-4choices.yaml
MMLU = ["college_physics", "college_chemistry", "college_biology", "high_school_physics", "high_school_chemistry",
        "high_school_biology", "conceptual_physics", "astronomy", "electrical_engineering", "medical_genetics",
        "virology", "college_medicine"]
MED_SUBJECTS = ("Biochemistry", "Physiology")
AGENT = {"type": "responses_api_agents", "name": "chain_and_choose_simple_agent"}


def norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", text.lower())[:100]


def row(source: str, subject: str, question: str, choices: list[str] | None, gold: int | str) -> dict:
    """`choices` are shuffled by a seed taken from the question; None means the options are in the question."""
    if choices is None:
        problem, options, letter = question, [], str(gold)
    else:
        order = list(range(len(choices)))
        random.Random(int(hashlib.md5(question.encode()).hexdigest(), 16)).shuffle(order)
        texts = [str(choices[i]).strip() for i in order]
        letter = "ABCD"[order.index(int(gold))]
        options = [{l: t} for l, t in zip("ABCD", texts)]
        problem = question.strip() + "\n" + "\n".join(f"{l}: {t}" for l, t in zip("ABCD", texts))
    return {
        "responses_create_params": {"input": [{"role": "user", "content": PROMPT + problem}]},
        "question": question, "options": options, "expected_answer": letter,
        "task_id": f"{source}-{hashlib.md5(question.encode()).hexdigest()[:16]}",
        "metadata": {"generator": source, "subject": subject}, "agent_ref": AGENT,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpqa", type=Path, nargs="+", required=True, help="files with GPQA questions (field `question`), to exclude")
    ap.add_argument("--chain", type=Path, default=Path("data/gpqa_targeted/chain_train.jsonl"))
    ap.add_argument("--chain-rows", type=int, default=500)
    ap.add_argument("--med-rows", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    from datasets import load_dataset

    gpqa = set()
    for p in a.gpqa:
        for l in open(p):
            gpqa.add(norm(json.loads(l)["question"]))
    print(f"{len(gpqa)} GPQA questions to exclude")

    rows = []
    for x in load_dataset("daman1209arora/jeebench", split="test"):
        if x["type"] == "MCQ" and x["gold"] in list("ABCD"):
            rows.append(row("jeebench", x["subject"], x["question"], None, x["gold"]))
    for subject in MMLU:
        for split in ("test", "validation", "dev"):
            for x in load_dataset("cais/mmlu", subject, split=split):
                if len(x["choices"]) == 4:
                    rows.append(row("mmlu", subject, x["question"], x["choices"], x["answer"]))
    med = [x for x in load_dataset("openlifescienceai/medmcqa", split="train")
           if x["choice_type"] == "single" and x["subject_name"] in MED_SUBJECTS and len(x["question"]) > 60]
    rng.shuffle(med)
    for x in med[: a.med_rows]:
        rows.append(row("medmcqa", x["subject_name"].lower(), x["question"], [x["opa"], x["opb"], x["opc"], x["opd"]], x["cop"]))
    if a.chain.exists():  # the hardest generated ones only
        chain = [json.loads(l) for l in open(a.chain)]
        chain = [r for r in chain if (r["metadata"]["generator"], r["metadata"]["n_steps"]) in
                 {("formula_chain", 5), ("formula_chain", 6), ("units", 4)}]
        rng.shuffle(chain)
        for r in chain[: a.chain_rows]:
            r["metadata"]["subject"] = f"{r['metadata']['n_steps']} steps"
            rows.append(r)

    seen, out, dropped = set(), [], Counter()
    for r in rows:
        key = norm(r["question"])
        if key in gpqa:
            dropped["also in GPQA"] += 1
        elif key in seen:
            dropped["duplicate"] += 1
        else:
            seen.add(key)
            out.append(r)
    rng.shuffle(out)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(out)} questions to {a.out}; dropped {dict(dropped)}")
    for (g, s), n in sorted(Counter((r["metadata"]["generator"], r["metadata"]["subject"]) for r in out).items()):
        print(f"  {g:14s} {s:26s} {n:5d}")
    print("gold letters:", dict(sorted(Counter(r["expected_answer"] for r in out).items())))


if __name__ == "__main__":
    main()
