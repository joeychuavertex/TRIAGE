#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Step 2b: our own failure analysis of GPQA Diamond rollouts from NeMo Gym.

BLADE (step 2a) gives an agent-written, evidence-backed narrative. This script
is the deterministic half: it computes the numbers BLADE's workflow asks for
(pass@1, pass@k, maj@k, outcome buckets) plus GPQA-specific signals, and labels
every failed rollout with ONE primary root cause using BLADE's taxonomy
(KG / UK / BI / TI) so both analyses can be compared line by line.

Usage
-----
    python analysis/analyze_gpqa.py \
        --rollouts results/base/gpqa.jsonl \
        --inputs   results/base/gpqa_materialized_inputs.jsonl \
        --domains  analysis/gpqa_domains.csv \
        --max-output-tokens 30000 \
        --out      results/base/analysis

Only --rollouts is required. Outputs: report.md, summary.json, per_task.csv,
per_rollout.csv.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Optional

LETTERS = "ABCD"

# --- text helpers --------------------------------------------------------------------

_THINK = re.compile(r"<think>(.*?)(?:</think>|\Z)", re.DOTALL | re.IGNORECASE)
_COMMIT = re.compile(
    r"(?:answer|option|choice)\s*(?:is|should be|must be|would be|=|:)?\s*\**\s*\(?\[?([A-D])\b(?![a-z])",
    re.IGNORECASE,
)
_RUMINATION = re.compile(r"\b(wait|hmm|alternatively|but actually|let me re-?check|on second thought)\b", re.I)


def _texts(row: dict) -> tuple[str, str]:
    """Return (reasoning_text, final_text) from a Gym rollout row."""
    reasoning, final = [], []
    for item in (row.get("response") or {}).get("output") or []:
        t = item.get("type")
        if t == "reasoning":
            for key in ("content", "summary"):
                for c in item.get(key) or []:
                    if isinstance(c, dict) and c.get("text"):
                        reasoning.append(c["text"])
        elif t == "message":
            content = item.get("content")
            if isinstance(content, str):
                final.append(content)
            else:
                for c in content or []:
                    if isinstance(c, dict) and c.get("type") == "output_text":
                        final.append(c.get("text", ""))
    final_text = "\n".join(final)
    # Qwen3 without a reasoning parser keeps <think> inline in the message.
    inline = _THINK.findall(final_text)
    if inline:
        reasoning.extend(inline)
        final_text = _THINK.sub("", final_text)
    return "\n".join(reasoning), final_text


def _last_commit(text: str) -> Optional[str]:
    m = _COMMIT.findall(text[-4000:])  # only the end of the chain: what it concluded
    return m[-1].upper() if m else None


def _entropy(counter: Counter) -> float:
    n = sum(counter.values())
    return -sum((c / n) * math.log2(c / n) for c in counter.values() if c) if n else 0.0


# --- loading -------------------------------------------------------------------------


def load_jsonl(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def load_domains(path: Optional[Path]) -> dict[str, dict]:
    if not path or not path.exists():
        return {}
    with open(path) as f:
        return {r["task_id"]: r for r in csv.DictReader(f)}


def task_key(row: dict, idx_fallback: int) -> int:
    for k in ("_ng_task_index", "task_index"):
        if k in row:
            return int(row[k])
    return idx_fallback


# --- per-rollout features ------------------------------------------------------------


def rollout_features(row: dict, max_out: Optional[int]) -> dict:
    resp = row.get("response") or {}
    usage = resp.get("usage") or {}
    reasoning, final = _texts(row)
    out_tok = usage.get("output_tokens")
    status = resp.get("status")
    incomplete = resp.get("incomplete_details")
    raw_msg = json.dumps(resp.get("output") or [])
    unclosed_think = "<think>" in raw_msg and "</think>" not in raw_msg
    near_cap = bool(max_out and out_tok and out_tok >= 0.98 * max_out)
    truncated = bool(status == "incomplete" or incomplete or unclosed_think or near_cap)
    pred = row.get("extracted_answer")
    pred = pred.upper() if isinstance(pred, str) and pred.upper() in LETTERS else None
    concluded = _last_commit(reasoning) if reasoning else None
    n_words = max(1, len((reasoning + " " + final).split()))
    return {
        "reward": float(row.get("reward") or 0.0),
        "pred": pred,
        "gold": (row.get("expected_answer") or "").upper() or None,
        "out_tokens": out_tok,
        "truncated": truncated,
        "no_answer": pred is None,
        "concluded": concluded,
        "mismatch": bool(concluded and pred and concluded != pred),
        "rumination_per_1k_words": 1000 * len(_RUMINATION.findall(reasoning)) / n_words,
    }


# --- labelling -----------------------------------------------------------------------

LABELS = {
    "BI_truncated": "BI: ran out of token budget before committing to an answer",
    "BI_format": "BI: finished but no parsable 'Answer: X' line",
    "BI_mismatch": "BI: reasoning concluded one option, final line gave another",
    "UK_unstable": "UK: wrong here, but the same task is solved in other repeats",
    "KG_confident": "KG/TI: never solved, converges on the same wrong option (check key, else knowledge gap)",
    "KG_diffuse": "KG: never solved, answers scattered (guessing)",
}


def label_failure(f: dict, task: dict) -> str:
    if f["truncated"] and f["no_answer"]:
        return "BI_truncated"
    if f["no_answer"]:
        return "BI_format"
    if f["mismatch"]:
        return "BI_mismatch"
    if task["pass_rate"] > 0:
        return "UK_unstable"
    if task["modal_share"] >= 0.75:
        return "KG_confident"
    return "KG_diffuse"


# --- main analysis -------------------------------------------------------------------


def analyze(rows, inputs, domains, max_out) -> tuple[dict, list[dict], list[dict]]:
    by_task: dict[int, list[dict]] = defaultdict(list)
    first_row: dict[int, dict] = {}
    for i, r in enumerate(rows):
        k = task_key(r, i)
        f = rollout_features(r, max_out)
        f["task"] = k
        f["rollout"] = r.get("_ng_rollout_index", len(by_task[k]))
        by_task[k].append(f)
        first_row.setdefault(k, r)

    inputs_by_idx = {task_key(r, i): r for i, r in enumerate(inputs or [])}

    tasks = []
    for k, fs in sorted(by_task.items()):
        src = inputs_by_idx.get(k, first_row[k])
        tid = src.get("task_id") or src.get("uuid") or str(k)
        dom = domains.get(tid, {})
        preds = Counter(f["pred"] or "none" for f in fs)
        modal, modal_n = preds.most_common(1)[0]
        gold = fs[0]["gold"]
        pr = sum(f["reward"] for f in fs) / len(fs)
        tasks.append(
            {
                "task": k,
                "task_id": tid,
                "domain": dom.get("domain", "unknown"),
                "subdomain": dom.get("subdomain", "unknown"),
                "n": len(fs),
                "pass_rate": pr,
                "bucket": "always" if pr == 1 else ("never" if pr == 0 else "sometimes"),
                "gold": gold,
                "modal_answer": modal,
                "modal_share": modal_n / len(fs),
                "maj_correct": modal == gold,
                "answer_entropy_bits": round(_entropy(preds), 3),
                "median_out_tokens": st.median([f["out_tokens"] for f in fs if f["out_tokens"]] or [0]),
                "truncation_rate": sum(f["truncated"] for f in fs) / len(fs),
            }
        )
    task_by_k = {t["task"]: t for t in tasks}

    rollouts = []
    for k, fs in by_task.items():
        for f in fs:
            f = dict(f)
            f["label"] = "PASS" if f["reward"] >= 1 else label_failure(f, task_by_k[k])
            f["domain"] = task_by_k[k]["domain"]
            rollouts.append(f)

    n_r, n_t = len(rollouts), len(tasks)
    fails = [r for r in rollouts if r["label"] != "PASS"]
    label_counts = Counter(r["label"] for r in fails)

    def pct(x):
        return round(100 * x, 2)

    pass1 = sum(r["reward"] for r in rollouts) / n_r
    passk = sum(t["pass_rate"] > 0 for t in tasks) / n_t
    majk = sum(t["maj_correct"] for t in tasks) / n_t
    cons = sum(t["pass_rate"] == 1 for t in tasks) / n_t
    k_rep = round(st.mean(t["n"] for t in tasks))

    # accuracy vs response length (quartiles of output tokens)
    with_tok = sorted([r for r in rollouts if r["out_tokens"]], key=lambda r: r["out_tokens"])
    length_q = []
    if len(with_tok) >= 8:
        q = len(with_tok) // 4
        for i in range(4):
            chunk = with_tok[i * q : (i + 1) * q if i < 3 else None]
            length_q.append(
                {
                    "quartile": i + 1,
                    "tokens_range": [chunk[0]["out_tokens"], chunk[-1]["out_tokens"]],
                    "accuracy_pct": pct(sum(r["reward"] for r in chunk) / len(chunk)),
                    "truncated_pct": pct(sum(r["truncated"] for r in chunk) / len(chunk)),
                }
            )

    # position bias: predicted letter vs gold letter distribution
    pred_dist = Counter(r["pred"] or "none" for r in rollouts)
    gold_dist = Counter(r["gold"] for r in rollouts)

    # per-domain
    per_domain = {}
    for d in sorted({t["domain"] for t in tasks}):
        rs = [r for r in rollouts if r["domain"] == d]
        ts = [t for t in tasks if t["domain"] == d]
        per_domain[d] = {
            "tasks": len(ts),
            "pass@1_pct": pct(sum(r["reward"] for r in rs) / len(rs)),
            "pass@k_pct": pct(sum(t["pass_rate"] > 0 for t in ts) / len(ts)),
            "failure_labels": dict(Counter(r["label"] for r in rs if r["label"] != "PASS")),
        }

    # Headroom: points of pass@1 recoverable if a failure class were fixed.
    # BI fixes recover the rollout outright; UK fixes are bounded by the task's majority answer.
    headroom = {
        lbl: pct(c / n_r) for lbl, c in sorted(label_counts.items(), key=lambda kv: -kv[1])
    }

    tok_correct = [r["out_tokens"] for r in rollouts if r["out_tokens"] and r["reward"] >= 1]
    tok_wrong = [r["out_tokens"] for r in rollouts if r["out_tokens"] and r["reward"] < 1]

    # BLADE-style workflow funnel; each stage is a subset of the previous one.
    s1 = [r for r in rollouts if not r["truncated"]]
    s2 = [r for r in s1 if not r["no_answer"]]
    s3 = [r for r in s2 if not r["mismatch"]]
    s4 = [r for r in s3 if r["reward"] >= 1]
    funnel = [
        {"stage": name, "rollouts": len(x), "pct_of_started": pct(len(x) / n_r)}
        for name, x in (("started", rollouts), ("finished_in_budget", s1), ("parsable_answer", s2),
                        ("self_consistent", s3), ("correct", s4))
    ]

    summary = {
        "artifact": {"rollouts": n_r, "tasks": n_t, "repeats_per_task": k_rep},
        "funnel": funnel,
        "metrics": {
            "pass@1_pct": pct(pass1),
            f"pass@{k_rep}_pct": pct(passk),
            f"maj@{k_rep}_pct": pct(majk),
            "consistency_pct": pct(cons),
            "retry_value_pts": pct(passk - pass1),
            "majority_gain_pts": pct(majk - pass1),
        },
        "buckets": dict(Counter(t["bucket"] for t in tasks)),
        "failure_labels_share_of_failures_pct": {k: pct(v / max(1, len(fails))) for k, v in label_counts.items()},
        "headroom_pass@1_pts_if_class_fixed": headroom,
        "truncation_pct_of_rollouts": pct(sum(r["truncated"] for r in rollouts) / n_r),
        "no_answer_pct_of_rollouts": pct(sum(r["no_answer"] for r in rollouts) / n_r),
        "mismatch_pct_of_rollouts": pct(sum(r["mismatch"] for r in rollouts) / n_r),
        "median_out_tokens": {
            "correct": st.median(tok_correct) if tok_correct else None,
            "wrong": st.median(tok_wrong) if tok_wrong else None,
            "p90_correct": sorted(tok_correct)[int(0.9 * len(tok_correct))] if tok_correct else None,
        },
        "rumination_per_1k_words": {
            "correct": round(st.mean([r["rumination_per_1k_words"] for r in rollouts if r["reward"] >= 1] or [0]), 2),
            "wrong": round(st.mean([r["rumination_per_1k_words"] for r in rollouts if r["reward"] < 1] or [0]), 2),
        },
        "accuracy_by_length_quartile": length_q,
        "letter_distribution": {"predicted": dict(pred_dist), "gold": dict(gold_dist)},
        "per_domain": per_domain,
        "label_definitions": LABELS,
    }
    return summary, tasks, rollouts


def write_report(summary: dict, tasks: list[dict], out: Path, title: str) -> None:
    m = summary["metrics"]
    L = []
    L.append(f"# GPQA Diamond failure analysis — {title}\n")
    a = summary["artifact"]
    L.append(f"{a['tasks']} tasks × {a['repeats_per_task']} repeats = {a['rollouts']} rollouts.\n")
    L.append("## Headline metrics\n")
    L.append("| metric | value |\n|---|---|")
    for k, v in m.items():
        L.append(f"| {k} | {v} |")
    L.append("\n## Workflow funnel\n")
    L.append("| stage | rollouts | % of started |\n|---|---|---|")
    for f in summary["funnel"]:
        L.append(f"| {f['stage']} | {f['rollouts']} | {f['pct_of_started']} |")
    L.append("\n## Task outcome buckets\n")
    L.append("| bucket | tasks |\n|---|---|")
    for k in ("always", "sometimes", "never"):
        L.append(f"| {k} | {summary['buckets'].get(k, 0)} |")
    L.append("\n## Failure root causes (one primary label per failed rollout)\n")
    L.append("| label | meaning | % of failures | pass@1 pts if fixed (upper bound) |\n|---|---|---|---|")
    for k, v in sorted(summary["failure_labels_share_of_failures_pct"].items(), key=lambda kv: -kv[1]):
        L.append(f"| `{k}` | {LABELS[k]} | {v} | {summary['headroom_pass@1_pts_if_class_fixed'][k]} |")
    L.append("\n## Length and budget\n")
    L.append(
        f"- Truncated rollouts: {summary['truncation_pct_of_rollouts']}% · no parsable answer: "
        f"{summary['no_answer_pct_of_rollouts']}% · concluded-X-answered-Y: {summary['mismatch_pct_of_rollouts']}%"
    )
    mt = summary["median_out_tokens"]
    L.append(f"- Median output tokens: correct {mt['correct']}, wrong {mt['wrong']} (p90 of correct: {mt['p90_correct']})")
    rm = summary["rumination_per_1k_words"]
    L.append(f"- 'wait / hmm / alternatively' per 1k words: correct {rm['correct']}, wrong {rm['wrong']}\n")
    if summary["accuracy_by_length_quartile"]:
        L.append("| length quartile | tokens | accuracy % | truncated % |\n|---|---|---|---|")
        for q in summary["accuracy_by_length_quartile"]:
            L.append(f"| Q{q['quartile']} | {q['tokens_range'][0]}–{q['tokens_range'][1]} | {q['accuracy_pct']} | {q['truncated_pct']} |")
    L.append("\n## Per domain\n")
    L.append("| domain | tasks | pass@1 % | pass@k % | top failure label |\n|---|---|---|---|---|")
    for d, v in summary["per_domain"].items():
        top = max(v["failure_labels"].items(), key=lambda kv: kv[1])[0] if v["failure_labels"] else "-"
        L.append(f"| {d} | {v['tasks']} | {v['pass@1_pct']} | {v['pass@k_pct']} | `{top}` |")
    L.append("\n## Answer-letter distribution\n")
    ld = summary["letter_distribution"]
    L.append("| letter | predicted | gold |\n|---|---|---|")
    for l in list(LETTERS) + ["none"]:
        L.append(f"| {l} | {ld['predicted'].get(l, 0)} | {ld['gold'].get(l, 0)} |")
    L.append("\n## Highest-signal tasks: sometimes-pass with the lowest pass rate\n")
    some = sorted([t for t in tasks if t["bucket"] == "sometimes"], key=lambda t: t["pass_rate"])[:10]
    L.append("| task_id | domain | pass rate | gold | modal | entropy |\n|---|---|---|---|---|---|")
    for t in some:
        L.append(f"| {t['task_id']} | {t['domain']} | {t['pass_rate']:.2f} | {t['gold']} | {t['modal_answer']} | {t['answer_entropy_bits']} |")
    L.append("\n## Never-pass, confidently wrong (audit these answer keys first)\n")
    conf = sorted([t for t in tasks if t["bucket"] == "never" and t["modal_share"] >= 0.75], key=lambda t: -t["modal_share"])[:10]
    L.append("| task_id | domain | gold | modal (share) |\n|---|---|---|---|")
    for t in conf:
        L.append(f"| {t['task_id']} | {t['domain']} | {t['gold']} | {t['modal_answer']} ({t['modal_share']:.2f}) |")
    (out / "report.md").write_text("\n".join(L) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rollouts", type=Path, required=True)
    ap.add_argument("--inputs", type=Path, help="*_materialized_inputs.jsonl written by gym eval run")
    ap.add_argument("--domains", type=Path, help="CSV with task_id,domain,subdomain (see fetch_gpqa_domains.py)")
    ap.add_argument("--max-output-tokens", type=int, default=None)
    ap.add_argument("--title", default=None)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    rows = load_jsonl(a.rollouts)
    inputs = load_jsonl(a.inputs) if a.inputs and a.inputs.exists() else None
    summary, tasks, rollouts = analyze(rows, inputs, load_domains(a.domains), a.max_output_tokens)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2))
    for name, data in (("per_task.csv", tasks), ("per_rollout.csv", rollouts)):
        with open(a.out / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0].keys()))
            w.writeheader()
            w.writerows(data)
    write_report(summary, tasks, a.out, a.title or a.rollouts.parent.name)
    print(json.dumps(summary["metrics"], indent=2))
    print(f"report -> {a.out / 'report.md'}")


if __name__ == "__main__":
    main()
