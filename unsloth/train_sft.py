#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Supervised fine-tuning of Qwen3-8B (LoRA, Unsloth) on game turns from unsloth/build_game_sft.py. One GPU.

    python unsloth/train_sft.py --data data/game_sft/train.jsonl --out ~/ckpt/game_sft

Each row is a game in progress (`messages`) and the turn to imitate (`reasoning`, `command`). The loss is
taken on that turn only, written as the model writes it in thinking mode:

    <think>\n{reasoning}\n</think>\n\n{command}<|im_end|>

Earlier commands in the history are context, not targets: some of them were mistakes.
The adapter is saved to <out>/lora; merge it with unsloth/merge_lora.py.
"""

import argparse
import json
import random
from pathlib import Path

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--data", type=Path, required=True)
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--model", default="Qwen/Qwen3-8B")
ap.add_argument("--max-seq-length", type=int, default=8192)
ap.add_argument("--lora-rank", type=int, default=32)
ap.add_argument("--learning-rate", type=float, default=5e-5)
ap.add_argument("--epochs", type=float, default=2.0)
ap.add_argument("--batch-size", type=int, default=4)
ap.add_argument("--grad-accum", type=int, default=4)
ap.add_argument("--val-share", type=float, default=0.05)
ap.add_argument("--seed", type=int, default=3407)
args = ap.parse_args()

from unsloth import FastLanguageModel  # noqa: E402  (first: it patches transformers)

import torch  # noqa: E402
from transformers import Trainer, TrainingArguments  # noqa: E402

model, tokenizer = FastLanguageModel.from_pretrained(model_name=args.model, max_seq_length=args.max_seq_length, load_in_4bit=False)
model = FastLanguageModel.get_peft_model(
    model, r=args.lora_rank, lora_alpha=args.lora_rank * 2,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    use_gradient_checkpointing="unsloth", random_state=args.seed,
)


def encode(row: dict) -> dict | None:
    prompt = tokenizer.apply_chat_template(row["messages"], add_generation_prompt=True, tokenize=False, enable_thinking=True)
    target = f"<think>\n{row['reasoning']}\n</think>\n\n{row['command']}<|im_end|>\n"
    p = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    t = tokenizer(target, add_special_tokens=False)["input_ids"]
    if len(p) + len(t) > args.max_seq_length:
        return None
    return {"input_ids": p + t, "labels": [-100] * len(p) + t}


rows = [json.loads(l) for l in open(args.data) if l.strip()]
random.Random(args.seed).shuffle(rows)
encoded = [e for e in map(encode, rows) if e]
n_val = max(1, int(len(encoded) * args.val_share))
val, train = encoded[:n_val], encoded[n_val:]
print(f"{len(rows)} rows, {len(rows) - len(encoded)} dropped as longer than {args.max_seq_length} tokens; "
      f"train {len(train)}, validation {len(val)}; target tokens median "
      f"{sorted(sum(x != -100 for x in e['labels']) for e in encoded)[len(encoded) // 2]}")


def collate(batch: list[dict]) -> dict:
    n = max(len(b["input_ids"]) for b in batch)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    return {
        "input_ids": torch.tensor([b["input_ids"] + [pad] * (n - len(b["input_ids"])) for b in batch]),
        "attention_mask": torch.tensor([[1] * len(b["input_ids"]) + [0] * (n - len(b["input_ids"])) for b in batch]),
        "labels": torch.tensor([b["labels"] + [-100] * (n - len(b["labels"])) for b in batch]),
    }


steps_per_epoch = max(1, len(train) // (args.batch_size * args.grad_accum))
training_kwargs = dict(
    output_dir=str(args.out / "checkpoints"),
    per_device_train_batch_size=args.batch_size,
    per_device_eval_batch_size=args.batch_size,
    gradient_accumulation_steps=args.grad_accum,
    learning_rate=args.learning_rate,
    num_train_epochs=args.epochs,
    warmup_steps=max(1, steps_per_epoch // 10),
    lr_scheduler_type="cosine",
    weight_decay=0.001,
    optim="adamw_8bit",
    bf16=True,
    logging_steps=5,
    eval_strategy="steps",
    eval_steps=max(1, steps_per_epoch // 2),
    save_strategy="no",
    report_to="none",
    seed=args.seed,
)
# TrainingArguments changes between transformers releases: pass what this one has.
import inspect  # noqa: E402

known = set(inspect.signature(TrainingArguments.__init__).parameters)
skipped = sorted(k for k in training_kwargs if k not in known)
if skipped:
    print(f"TrainingArguments has no field {skipped}: left out")
trainer = Trainer(model=model, train_dataset=train, eval_dataset=val, data_collator=collate,
                  args=TrainingArguments(**{k: v for k, v in training_kwargs.items() if k in known}))
before = trainer.evaluate()
print(f"validation loss before training: {before['eval_loss']:.4f}")
trainer.train()
after = trainer.evaluate()
print(f"validation loss after training: {after['eval_loss']:.4f} (before {before['eval_loss']:.4f})")

adapter = args.out / "lora"
model.save_pretrained(str(adapter))
tokenizer.save_pretrained(str(adapter))
json.dump({"args": {k: str(v) for k, v in vars(args).items()}, "train_rows": len(train), "val_rows": len(val),
           "val_loss_before": before["eval_loss"], "val_loss_after": after["eval_loss"],
           "log_history": trainer.state.log_history}, open(args.out / "train_log.json", "w"), indent=1)
print(f"saved the LoRA adapter to {adapter}")
