# SPDX-License-Identifier: Apache-2.0
"""CPU-only end-to-end test of the analysis pipeline on synthetic rollouts.

    python -m pytest -q tests
"""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def run(*args):
    subprocess.run([PY, *map(str, args)], check=True, cwd=ROOT, capture_output=True, text=True)


def test_end_to_end(tmp_path: Path) -> None:
    for scen in ("base", "after"):
        d = tmp_path / scen
        run("analysis/make_synthetic_rollouts.py", "--scenario", scen, "--out", d)
        run("analysis/analyze_gpqa.py", "--rollouts", d / "gpqa.jsonl", "--inputs", d / "gpqa_materialized_inputs.jsonl",
            "--domains", d / "gpqa_domains.csv", "--max-output-tokens", 30000, "--out", d / "analysis")

    s = json.loads((tmp_path / "base/analysis/summary.json").read_text())
    assert s["artifact"] == {"rollouts": 1584, "tasks": 198, "repeats_per_task": 8}
    assert 55 < s["metrics"]["pass@1_pct"] < 70  # calibrated near Qwen3-8B's published 62.0
    stages = [f["rollouts"] for f in s["funnel"]]
    assert stages == sorted(stages, reverse=True), "funnel must be monotone"
    assert set(s["failure_labels_share_of_failures_pct"]) <= set(s["label_definitions"])
    assert abs(sum(s["failure_labels_share_of_failures_pct"].values()) - 100) < 0.1

    run("analysis/capability_map.py", "--summary", tmp_path / "base/analysis/summary.json", "--out", tmp_path / "plan")
    plan = json.loads((tmp_path / "plan/plan.json").read_text())
    assert plan["capabilities_ranked"][0]["id"] == "C2_multistep_derivation_reliability"
    assert "C4_domain_knowledge" in plan["not_addressed_by_this_run"]
    assert abs(sum(plan["env_mix"].values()) - 1) < 0.01
    assert plan["grpo"]["max_total_sequence_length"] in (8192, 12288, 16384)

    run("analysis/compare_runs.py", "--base", tmp_path / "base/analysis", "--candidate", tmp_path / "after/analysis",
        "--out", tmp_path / "cmp.md")
    assert "paired bootstrap" in (tmp_path / "cmp.md").read_text()


def test_build_mix(tmp_path: Path) -> None:
    sys.path.insert(0, str(ROOT / "envs" / "chain_and_choose"))
    from generator import generate  # noqa: E402

    chain = generate(20, 0, ["scaling", "units", "formula_chain"], 2, 4)
    rg = [{"responses_create_params": {"input": [{"role": "user", "content": "2+2?"}]}, "question": "2+2?",
           "answer": "4", "metadata": {"source_dataset": "basic_arithmetic"},
           "agent_ref": {"type": "responses_api_agents", "name": "reasoning_gym_simple_agent"}}] * 10
    for name, rows in (("c.jsonl", chain), ("r.jsonl", rg)):
        (tmp_path / name).write_text("".join(json.dumps(r) + "\n" for r in rows))
    run("scripts/build_mix.py", "--chain-train", tmp_path / "c.jsonl", "--chain-val", tmp_path / "c.jsonl",
        "--rg-train", tmp_path / "r.jsonl", "--rg-val", tmp_path / "r.jsonl", "--out-dir", tmp_path / "mix")
    rows = [json.loads(l) for l in open(tmp_path / "mix/train.jsonl")]
    assert len(rows) == 30
    rg_rows = [r for r in rows if r["agent_ref"]["name"] == "reasoning_gym_simple_agent"]
    assert all("<answer></answer>" in r["responses_create_params"]["input"][-1]["content"] for r in rg_rows)


def test_analyze_tales(tmp_path: Path) -> None:
    def episode(task, rep, norm, won, terminated, acts):
        out = []
        for a in acts:
            out += [{"type": "reasoning", "summary": []},
                    {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": a}]},
                    {"type": "message", "role": "user", "content": "ok"}]
        return {"_ng_task_index": task, "_ng_rollout_index": rep, "terminated": terminated, "truncated": not terminated,
                "reward": norm, "info": {"norm_score": norm, "won": won, "step_count": len(acts)},
                "response": {"output": out, "usage": {"output_tokens": 100 * len(acts)}}}

    inputs = [{"_ng_task_index": 0, "framework": "textworld", "game": "A"},
              {"_ng_task_index": 1, "framework": "jericho", "game": "B"}]
    rows = [episode(0, 0, 1.0, True, True, ["open door", "take key"]),
            episode(0, 1, 0.5, False, False, ["look", "look", "look", "look"]),      # stuck_loop
            episode(1, 0, 0.0, False, True, ["jump"]),                               # lost
            episode(1, 1, 0.2, False, False, ["north", "", "", ""])]                 # context_overflow
    (tmp_path / "in.jsonl").write_text("".join(json.dumps(r) + "\n" for r in inputs))
    (tmp_path / "roll.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    run("analysis/analyze_tales.py", "--rollouts", tmp_path / "roll.jsonl", "--inputs", tmp_path / "in.jsonl",
        "--out", tmp_path / "out")
    s = json.loads((tmp_path / "out/summary.json").read_text())
    assert s["overall"]["score_pct"] == 42.5          # mean of game A (0.75) and game B (0.10)
    assert s["overall"]["sometimes"] == 1 and s["overall"]["never"] == 1
    assert set(s["failure_labels"]) == {"stuck_loop", "lost", "context_overflow"}
    assert abs(sum(v["score_pts_if_fixed"] for v in s["failure_labels"].values()) - 57.5) < 0.01


def test_analyze_rg(tmp_path: Path) -> None:
    def rollouts(path: Path, lift: float) -> None:
        import random
        rng = random.Random(1)
        with open(path, "w") as f, open(tmp_path / "inputs.jsonl", "w") as fi:
            for g, (group, task, p) in enumerate((("trained", "syllogism", 0.4), ("held_out", "aiw", 0.6))):
                for i in range(30):
                    fi.write(json.dumps({"metadata": {"source_dataset": task, "source_index": i, "eval_group": group}}) + "\n")
                    for _ in range(3):
                        ok = rng.random() < p + (lift if group == "trained" else 0)
                        f.write(json.dumps({
                            "task_name": task, "score": float(ok), "reward": float(ok), "_ng_task_index": 30 * g + i,
                            "response": {"output": [{"type": "message", "content": [
                                {"type": "output_text", "text": "<answer>x</answer>"}]}],
                                "usage": {"output_tokens": 900}},
                        }) + "\n")

    rollouts(tmp_path / "base.jsonl", 0.0)
    rollouts(tmp_path / "cand.jsonl", 0.5)
    run("analysis/analyze_rg.py", "--rollouts", tmp_path / "base.jsonl", "--inputs", tmp_path / "inputs.jsonl", "--out", tmp_path / "base")
    run("analysis/analyze_rg.py", "--rollouts", tmp_path / "cand.jsonl", "--inputs", tmp_path / "inputs.jsonl", "--out", tmp_path / "cand",
        "--base", tmp_path / "base", "--compare-out", tmp_path / "cmp.md")
    s = json.loads((tmp_path / "base/summary.json").read_text())
    assert s["artifact"] == {"rollouts": 180, "items": 60, "tasks": 2, "repeats_per_item": [3]}
    assert set(s["groups"]) == {"all", "trained", "held_out"}
    assert s["groups"]["all"]["truncated_pct"] == 0 and s["groups"]["all"]["no_answer_tag_pct"] == 0
    cmp_lines = (tmp_path / "cmp.md").read_text().splitlines()
    assert any(l.startswith("| trained |") and l.endswith("| better |") for l in cmp_lines)


def test_lab_escape_data_and_report(tmp_path: Path) -> None:
    """Lab Escape rows -> mix, and the report on hand-made rollouts of both kinds (no NeMo Gym needed)."""
    gen = "envs/lab_escape/generator.py"
    run(gen, "decisions", "--size", 40, "--seed", 1, "--output", tmp_path / "lab_train.jsonl")
    run(gen, "decisions", "--size", 10, "--seed", 2, "--output", tmp_path / "lab_val.jsonl")
    run(gen, "episodes", "--size", 4, "--seed", 9, "--doors", "1,2", "--output", tmp_path / "episodes.jsonl")
    run("envs/lab_escape/solver.py", "--seeds", "0-49", "--doors", 2, "--steps", 4)
    run("scripts/build_mix.py", "--extra-train", tmp_path / "lab_train.jsonl", "--extra-val", tmp_path / "lab_val.jsonl",
        "--out-dir", tmp_path / "mix")
    rows = [json.loads(l) for l in open(tmp_path / "mix/train.jsonl")]
    assert len(rows) == 40 and {r["agent_ref"]["name"] for r in rows} == {"lab_escape_simple_agent"}
    assert all(r["responses_create_params"]["input"][-1]["role"] == "user" for r in rows)

    door = lambda steps, *entries: {"door": 0, "kind": "growth", "family": "linear", "steps": steps, "tries": len(entries),  # noqa: E731
                                    "solved": entries[-1][0] == "correct", "fatal": entries[-1][0] == "fatal_high",
                                    "entries": [{"value": 1, "outcome": o, "slip": s} for o, s in entries]}
    episode = lambda score, d: {"reward": score, "info": {"norm_score": score, "won": score > 0, "step_count": 10,  # noqa: E731
                                                          "rejected_commands": 2, "help_used": True, "doors": [d]}}
    episodes = [episode(1.0, door(3, ("correct", None))),
                episode(0.5, door(3, ("low", "ignored_modifier"), ("correct", None))),
                episode(0.0, door(4, ("low", "wrong_rule"), ("high", "other"), ("high", "other"))),
                episode(0.0, door(4, ("fatal_high", "inverted_ratio")))]
    (tmp_path / "ep.jsonl").write_text("".join(json.dumps(r) + "\n" for r in episodes))
    run("analysis/lab_escape_report.py", "--rollouts", tmp_path / "ep.jsonl", "--baseline", tmp_path / "ep.jsonl",
        "--out", tmp_path / "ep.md")
    text = (tmp_path / "ep.md").read_text()
    assert "| first-try accuracy (first dial entry correct) | 25.0% (1/4) | 25.0% (1/4) |" in text
    assert "feedback) | 50.0% (1/2) |" in text                # two doors got feedback after a wrong first entry; one was opened
    assert "| ignored_modifier | 1 | 1 |" in text and "| other | 2 | 2 |" in text

    decisions = [{"_ng_task_index": 0, "reward": 1.0, "outcome": "dial_correct", "attempt": 1, "state_kind": "first_try", "game": {"steps": 3}},
                 {"_ng_task_index": 0, "reward": 0.0, "outcome": "dial_wrong", "attempt": 1, "slip": "wrong_rule", "state_kind": "first_try", "game": {"steps": 3}},
                 {"_ng_task_index": 1, "reward": 0.5, "outcome": "dial_correct", "attempt": 2, "state_kind": "after_slip", "game": {"steps": 3}},
                 {"_ng_task_index": 2, "reward": 0.2, "outcome": "useful", "state_kind": "explore", "game": {"steps": 2}},
                 {"_ng_task_index": 2, "reward": 0.0, "outcome": "rejected", "state_kind": "explore", "game": {"steps": 2}}]
    (tmp_path / "dec.jsonl").write_text("".join(json.dumps(r) + "\n" for r in decisions))
    run("analysis/lab_escape_report.py", "--rollouts", tmp_path / "dec.jsonl", "--out", tmp_path / "dec.md")
    text = (tmp_path / "dec.md").read_text()
    assert "| first-try accuracy (first dial entry correct) | 50.0% (1/2) |" in text
    assert "what GRPO learns from) | 66.7% (2/3) |" in text and "| wrong_rule | 1 |" in text
