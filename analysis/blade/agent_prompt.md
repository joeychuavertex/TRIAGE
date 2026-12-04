Paste this into Claude Code or Codex CLI, opened in your NeMo Gym clone (so it discovers
`.agents/skills/nemo-gym-blade-analysis` and `benchmarks/gpqa/skill/SKILL.md`).

---

Use the nemo-gym-blade-analysis skill together with benchmarks/gpqa/skill/SKILL.md.

Analyze the GPQA Diamond runs in benchmarks/gpqa/rollouts/:
- qwen3_8b_think.jsonl  — Qwen3-8B, thinking mode, 8 repeats, temperature 0.6, max 30k output tokens
- qwen3_8b_nothink.jsonl — same model and prompt, thinking disabled

Sidecars for each run (aggregate metrics, reward profiles, materialized inputs) and our deterministic analysis
(benchmarks/gpqa/rollouts/sidecars/analysis_think/summary.json, per_task.csv) are in benchmarks/gpqa/rollouts/sidecars/;
use their numbers.

I need to know:
1. Which tasks fail, and the dominant failure modes, with task-level evidence (task ids, repeat ids, the
   step where a passing and a failing repeat diverge).
2. Which failures are trainable with GRPO on verifiable tasks and which are not (knowledge gaps, key issues).
3. The intervention most likely to raise pass@1 for the thinking-mode run, and what capability a training
   environment would have to exercise to deliver it.

Write the report to benchmarks/gpqa/golden_reports/qwen3_8b_think_golden_report.md using the BLADE report
structure, and a metrics sidecar benchmarks/gpqa/golden_reports/qwen3_8b_think_golden_report_metrics.json with
the headline numbers. Do not quote full GPQA questions.
