---
name: gpqa-diamond-blade-analysis
description: >-
  Use when analyzing NeMo Gym GPQA Diamond rollouts (benchmarks/gpqa, mcqa
  resources server, lenient_answer_colon_md grading) to explain a score, compare
  two runs of a reasoning model, or decide what training intervention to try
  next. Extends the generic nemo-gym-blade-analysis skill with GPQA's funnel,
  failure labels and evidence rules.
---

# GPQA Diamond — BLADE analysis skill

## Overview

GPQA Diamond is 198 four-option questions in physics (86), chemistry (93) and biology (19), written so that
the wrong options are what a capable non-expert would get by making a plausible mistake. A single rollout is one
model reply; reward is 1.0 when the last `Answer: X` line matches the gold letter, else 0.0. With
`num_repeats: 8` every task has eight independent samples, so task-level pass rates are available.

Follow the generic `nemo-gym-blade-analysis` skill for report structure, evidence rules and the KG / UK / BI /
TI / IR / DA taxonomy. This file adds what is specific to GPQA.

## Input schema

Each line of `rollouts/*.jsonl` has:

- `_ng_task_index`, `_ng_rollout_index` — task and repeat ids (join to `*_materialized_inputs.jsonl` for `task_id`)
- `reward` (0/1), `expected_answer`, `extracted_answer` (null when no letter could be parsed)
- `response.output[]` — `reasoning` items (the chain of thought, when vLLM ran with a reasoning parser) and one
  `message` item with the final text
- `response.usage.output_tokens`, `response.status`, `response.incomplete_details` (truncation evidence)

Sidecars: `<run>_aggregate_metrics.json`, `<run>_reward_profiling.jsonl` (from `gym eval profile`), and, if
present, `analysis/summary.json` + `analysis/per_task.csv` from `analysis/analyze_gpqa.py`. Use the sidecar
numbers instead of recounting by hand, and say so.

## Workflow funnel

Report the count and share of rollouts that reach each stage:

1. **started** — a row exists for the (task, repeat) pair
2. **finished in budget** — not truncated (`status != incomplete`, no `max_output_tokens` reason, think block closed)
3. **parsable answer** — `extracted_answer` is a letter
4. **self-consistent** — the option the reasoning concludes is the option on the final line
5. **correct** — `reward == 1`

The biggest drop between adjacent stages is the first thing the executive summary names.

## Failure taxonomy (GPQA labels → BLADE codes)

Give each failed rollout ONE primary label:

| label | BLADE code | detection rule |
|---|---|---|
| `BI_truncated` | BI | truncated and no parsable answer |
| `BI_format` | BI | finished, no parsable answer |
| `BI_mismatch` | BI | reasoning's final commitment ≠ final answer letter |
| `UK_unstable` | UK | wrong, but the same task passes in ≥1 other repeat |
| `KG_confident` | KG or TI | task never passes and ≥75% of repeats choose the same wrong letter — read the question and key; if the key is defensible call it KG, otherwise TI |
| `KG_diffuse` | KG | task never passes and answers are spread out |

Infrastructure failures (missing rows, HTTP errors, empty responses with `status=failed`) are `IR` and are
excluded from model-quality claims.

## Analysis workflow

1. **Deterministic metrics first.** pass@1, pass@8, maj@8, consistency, coverage; buckets always / sometimes /
   never; label counts; accuracy by output-length quartile; predicted vs gold letter distribution; per domain.
2. **Trajectory reading.** For at least 5 sometimes-pass tasks, read one passing and one failing repeat side by
   side and name the step where they diverge (a dropped factor, a wrong reagent, a unit slip, an option
   misread). For at least 5 never-pass tasks, decide KG vs TI from the question text and the key.
3. **Causal synthesis.** Say which labels are trainable by RL on verifiable tasks (BI, UK) and which are not
   (KG needs knowledge; TI needs data repair). Estimate recoverable pass@1 points per label as an upper bound.

## Evidence rules specific to GPQA

- Never quote full GPQA questions in a shareable report (the dataset asks that it not be republished in plain
  text); cite `task_id` plus a short paraphrase.
- A correct letter reached through a wrong derivation is still a pass for the verifier; flag it as "lucky" only
  with trajectory evidence.
- Long outputs alone are not "overthinking": compare accuracy per length quartile and check whether long
  wrong answers were truncated or completed.

## Report template

Use the generic BLADE structure. In **Recommendations**, map every recommendation to a label and a concrete
intervention: environment (which verifiable game, which capability), training knob (sequence budget, group size),
data repair, or "not addressable by RL".
