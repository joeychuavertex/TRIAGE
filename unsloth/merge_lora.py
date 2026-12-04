#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Merge a LoRA adapter into its base model and save 16-bit weights that vLLM can serve.

    python unsloth/merge_lora.py --adapter ~/ckpt/unsloth_grpo/lora --out ~/ckpt/unsloth_grpo/merged

Plain transformers + peft, in its own process, so it does not depend on how the adapter was trained.
"""

import argparse

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--base", default="Qwen/Qwen3-8B")
ap.add_argument("--adapter", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()

base = AutoModelForCausalLM.from_pretrained(a.base, torch_dtype=torch.bfloat16, device_map="cpu")
merged = PeftModel.from_pretrained(base, a.adapter).merge_and_unload()
merged.save_pretrained(a.out, safe_serialization=True)
AutoTokenizer.from_pretrained(a.base).save_pretrained(a.out)  # the base tokenizer and chat template, unchanged
print(f"merged model saved to {a.out}")
