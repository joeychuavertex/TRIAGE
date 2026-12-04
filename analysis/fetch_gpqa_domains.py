#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Write analysis/gpqa_domains.csv: task_id -> high-level domain and subdomain.

GPQA is gated on Hugging Face: accept the terms at
https://huggingface.co/datasets/Idavidrein/gpqa and export HF_TOKEN first.
NeMo Gym's benchmarks/gpqa/prepare.py (v0.7.0) identifies each task by
uuid5(NAMESPACE_URL, question text), so task_id is computed the same way here and the join is exact.
The dataset's own "Record ID" is kept in a fourth column.
"""

import argparse
import csv
import os
import uuid

from datasets import load_dataset


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default="analysis/gpqa_domains.csv")
    a = ap.parse_args()
    ds = load_dataset("Idavidrein/gpqa", "gpqa_diamond", split="train", token=os.environ.get("HF_TOKEN"))
    with open(a.output, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["task_id", "domain", "subdomain", "record_id"])
        for ex in ds:
            task_id = str(uuid.uuid5(uuid.NAMESPACE_URL, ex["Question"]))
            w.writerow([task_id, ex["High-level domain"], ex["Subdomain"], ex["Record ID"]])
    print(f"wrote {len(ds)} rows -> {a.output}")


if __name__ == "__main__":
    main()
