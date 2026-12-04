#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""GRPO for Qwen3-8B with Unsloth, scored by NeMo Gym verifiers. One GPU.

    python unsloth/train_grpo.py --data data/gpqa_targeted/unsloth_train.jsonl --head-port 11005 --out ~/ckpt/unsloth_grpo

It follows Unsloth's NeMo Gym multi-environment notebook (the reward function posts each completion to the
`/verify` endpoint of the resources server that owns the row) and Unsloth's Qwen3 GRPO notebook (LoRA on a
16-bit model, generation through Unsloth's in-process vLLM). What differs:

* the model is Qwen/Qwen3-8B with its own chat template, so it trains in thinking mode, as it is evaluated;
* prompts may be several messages long (a Lab Escape game in progress);
* a completion cut off at the token budget is kept and scores 0, so the policy is pushed to finish;
* with --lab-chain-steps a Lab Escape command is rewarded by the rest of the game (envs/lab_escape/chain.py):
  the starting model plays on from the trained reply, and the reward is the discounted sum along the way;
* with --game-chain-steps a TALES move (env `tales`, rows from unsloth/build_game_grpo.py) is rewarded the same
  way, by the game score gained over it and the follow-up moves (envs/tales_step/chain.py);
* training stops at --max-steps or after --time-budget-min, whichever comes first, and the adapter is
  saved either way. Every scored completion is logged to <out>/rewards.jsonl.

The NeMo Gym servers must already be running (scripts/05_train_grpo.sh starts them).
"""

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("UNSLOTH_VLLM_STANDBY", "1")

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--data", type=Path, required=True)
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--model", default="Qwen/Qwen3-8B")
ap.add_argument("--head-port", type=int, default=11005)
ap.add_argument("--max-seq-length", type=int, default=8192)
ap.add_argument("--max-prompt-length", type=int, default=1536)
ap.add_argument("--lora-rank", type=int, default=32)
ap.add_argument("--learning-rate", type=float, default=2e-5)
ap.add_argument("--num-generations", type=int, default=8)
ap.add_argument("--prompts-per-step", type=int, default=8)
ap.add_argument("--max-steps", type=int, default=60)
ap.add_argument("--save-steps", type=int, default=10)
ap.add_argument("--time-budget-min", type=float, default=180)
ap.add_argument("--gpu-memory-utilization", type=float, default=0.55, help="share of the GPU for the in-process vLLM")
ap.add_argument("--no-fast-inference", action="store_true", help="generate with transformers instead of vLLM (slow)")
ap.add_argument("--lab-chain-steps", type=int, default=0,
                help="Lab Escape: reward a command by the rest of the game. After the trained reply the starting model "
                     "(--model, without the adapter) plays this many more commands; 0 = one-decision reward from Gym")
ap.add_argument("--game-chain-steps", type=int, default=0,
                help="TALES rows (env tales): reward a move by the game score gained over it and this many follow-up moves "
                     "played by the starting model (envs/tales_step/chain.py). Needs envs/tales_step/server.py running")
ap.add_argument("--game-url", default="http://127.0.0.1:11200", help="envs/tales_step/server.py")
ap.add_argument("--chain-gamma", type=float, default=0.85, help="discount per follow-up command")
ap.add_argument("--chain-max-tokens", type=int, default=2048, help="token budget of one follow-up reply")
ap.add_argument("--seed", type=int, default=3407)
args = ap.parse_args()
if (args.lab_chain_steps or args.game_chain_steps) and args.no_fast_inference:
    ap.error("--lab-chain-steps needs the in-process vLLM engine")

from unsloth import FastLanguageModel  # noqa: E402  (first: it patches transformers and trl)

import numpy as np  # noqa: E402
import requests  # noqa: E402
import yaml  # noqa: E402
from datasets import Dataset  # noqa: E402
from transformers import TrainerCallback  # noqa: E402
from trl import GRPOConfig, GRPOTrainer  # noqa: E402

fast = not args.no_fast_inference
load_kwargs = dict(model_name=args.model, max_seq_length=args.max_seq_length, load_in_4bit=False)
if fast:
    load_kwargs |= dict(fast_inference=True, max_lora_rank=args.lora_rank, gpu_memory_utilization=args.gpu_memory_utilization)
model, tokenizer = FastLanguageModel.from_pretrained(**load_kwargs)
model = FastLanguageModel.get_peft_model(
    model,
    r=args.lora_rank,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    lora_alpha=args.lora_rank * 2,
    use_gradient_checkpointing="unsloth",
    random_state=args.seed,
)

# --- NeMo Gym verifiers -------------------------------------------------------------------------------
config = None


def verify_url(env: str) -> str:
    global config
    if config is None:  # read on first use: a run on game chains alone needs no NeMo Gym server
        config = yaml.safe_load(requests.get(f"http://127.0.0.1:{args.head_port}/global_config_dict_yaml", timeout=10).text)
        if isinstance(config, str):
            config = yaml.safe_load(config)
    for block in config.values():
        server = (block.get("resources_servers") or {}).get(env) if isinstance(block, dict) else None
        if server and "port" in server:
            return f"http://{server['host']}:{server['port']}/verify"
    raise SystemExit(f"NeMo Gym has no resources server named {env} on head port {args.head_port}")


# --- data ---------------------------------------------------------------------------------------------
rows, dropped = [], 0
for line in open(args.data):
    row = json.loads(line)
    prompt = [{"role": m["role"], "content": m["content"]} for m in row["responses_create_params"]["input"]]
    n = len(tokenizer.apply_chat_template(prompt, add_generation_prompt=True, return_dict=False))
    if n > args.max_prompt_length:
        dropped += 1
        continue
    rows.append({"prompt": prompt, "env": row["env"], "verify_extra": json.dumps(row)})  # JSON text: rows differ in shape
envs = sorted({r["env"] for r in rows})
CHAIN_STEPS = {"lab_escape": args.lab_chain_steps, "tales": args.game_chain_steps}  # envs scored by playing on
if "tales" in envs and not args.game_chain_steps:
    raise SystemExit("the data has TALES rows: they are scored by playing on, so pass --game-chain-steps")
VERIFY = {env: verify_url(env) for env in envs if not CHAIN_STEPS.get(env)}
print(f"{len(rows)} prompts ({dropped} dropped as longer than {args.max_prompt_length} tokens); verifiers: {VERIFY}")
dataset = Dataset.from_list(rows)

args.out.mkdir(parents=True, exist_ok=True)
reward_log = open(args.out / "rewards.jsonl", "a")
state = {"calls": 0, "start": time.time(), "signal": []}
max_completion_length = args.max_seq_length - args.max_prompt_length


def score(env: str, extra: str, text: str) -> tuple[float, dict]:
    # Keep null fields: some verifiers require the key (Reasoning Gym's `answer` is null for propositional_logic).
    request = {k: v for k, v in json.loads(extra).items() if k != "env"}
    request["response"] = {
        "id": "resp", "created_at": 0, "model": args.model, "object": "response",
        "output": [{"id": "msg", "role": "assistant", "type": "message", "status": "completed",
                    "content": [{"type": "output_text", "text": text, "annotations": []}]}],
        "parallel_tool_calls": True, "tool_choice": "auto", "tools": [],
    }
    for attempt in range(3):
        try:
            reply = requests.post(VERIFY[env], json=request, timeout=120)
            if reply.status_code == 200:
                body = reply.json()
                return float(body.get("reward") or 0.0), body
            print(f"verify {env}: HTTP {reply.status_code} {reply.text[:200]}")
            break
        except requests.exceptions.RequestException as e:
            print(f"verify {env} failed ({attempt + 1}/3): {e}")
            time.sleep(2)
    # A verifier that does not answer must stop the run: a silent 0.0 would be trained on as a real reward.
    raise RuntimeError(f"the {env} verifier at {VERIFY[env]} did not score a completion; is `gym env start` still up?")


def make_chain(row: dict):
    if row["env"] == "tales":
        return GameChain(row, args.game_url, gamma=args.chain_gamma, horizon=args.game_chain_steps)
    return Chain(row["game"], row["responses_create_params"]["input"], gamma=args.chain_gamma, horizon=args.lab_chain_steps)


def play_chains(rows: list[dict], texts: list[str]) -> list[tuple[float, dict]]:
    """Reward by what follows: apply each trained reply, then let the starting model play on."""
    with ThreadPoolExecutor(32) as pool:  # a TALES move is an HTTP call, and a game start replays its history
        chains = list(pool.map(make_chain, rows))
        list(pool.map(lambda ct: ct[0].done or ct[0].advance(ct[1]), zip(chains, texts)))
        for _ in range(max(CHAIN_STEPS.values())):
            live, prompts = [], []
            for chain in chains:
                if chain.done:
                    continue
                prompt = tokenizer.apply_chat_template(chain.messages, add_generation_prompt=True, tokenize=False, enable_thinking=True)
                if len(tokenizer(prompt, add_special_tokens=False)["input_ids"]) + args.chain_max_tokens > args.max_seq_length:
                    chain.stop()  # the game so far no longer fits: what was earned up to here stands
                    continue
                live.append(chain)
                prompts.append(prompt)
            if not live:
                break
            # No lora_request: the engine's own weights, which are --model as loaded. The follow-up policy is the
            # same for every sample of a group, so differences in reward come from the trained reply.
            outputs = model.vllm_engine.generate(prompts, chain_params, use_tqdm=False)
            list(pool.map(lambda co: co[0].advance(co[1].outputs[0].text), zip(live, outputs)))
        list(pool.map(lambda c: c.close() if hasattr(c, "close") else None, chains))
    return [(c.total, c.summary()) for c in chains]


def reward_fn(completions, prompts=None, **kwargs):
    texts = [c[0]["content"] for c in completions]
    envs_, extras = list(kwargs["env"]), list(kwargs["verify_extra"])
    chained = [i for i, env in enumerate(envs_) if CHAIN_STEPS.get(env)]
    plain = [i for i in range(len(texts)) if i not in set(chained)]
    results: list = [None] * len(texts)
    with ThreadPoolExecutor(16) as pool:
        for i, r in zip(plain, pool.map(score, [envs_[i] for i in plain], [extras[i] for i in plain], [texts[i] for i in plain])):
            results[i] = r
    if chained:
        for i, r in zip(chained, play_chains([json.loads(extras[i]) for i in chained], [texts[i] for i in chained])):
            results[i] = r
    state["calls"] += 1
    for env, extra, text, (reward, body) in zip(kwargs["env"], kwargs["verify_extra"], texts, results):
        row = json.loads(extra)
        n_tok = len(tokenizer(text, add_special_tokens=False)["input_ids"])
        reward_log.write(json.dumps({
            "call": state["calls"], "minutes": round((time.time() - state["start"]) / 60, 2), "env": env,
            "task": (row.get("metadata") or {}).get("source_dataset") or row.get("state_kind") or (row.get("metadata") or {}).get("generator"),
            "reward": reward, "completion_tokens": n_tok, "truncated": n_tok >= max_completion_length - 2,
            "outcome": body.get("outcome") or body.get("chosen_error_model"), "slip": body.get("slip"),
            **{k: body[k] for k in ("first_reward", "chain", "won", "lost", "state_matches", "score") if k in body},
        }) + "\n")
    reward_log.flush()
    # GRPO learns from a group only when its rewards differ (the advantage is reward minus the group mean).
    # A step where few groups differ is mostly wasted, however high or low the mean reward is.
    values = [r for r, _ in results]
    groups = [values[i:i + args.num_generations] for i in range(0, len(values), args.num_generations)]
    differ = sum(len(set(g)) > 1 for g in groups)
    state["signal"].append({"call": state["calls"], "groups": len(groups), "differ": differ,
                            "mean_reward": round(float(np.mean(values)), 4)})
    print(f"[signal] step {state['calls']}: rewards differ in {differ}/{len(groups)} groups, mean reward {np.mean(values):.3f}", flush=True)
    return np.array(values)


class TimeBudget(TrainerCallback):
    def on_step_end(self, a, s, control, **kw):
        if (time.time() - state["start"]) / 60 > args.time_budget_min:
            print(f"time budget of {args.time_budget_min} min reached at step {s.global_step}: stopping")
            control.should_training_stop = True


config_kwargs = dict(
    temperature=1.0,
    learning_rate=args.learning_rate,
    weight_decay=0.001,
    warmup_steps=max(1, args.max_steps // 10),
    lr_scheduler_type="linear",
    optim="adamw_8bit",
    logging_steps=1,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=args.prompts_per_step * args.num_generations,  # one optimizer step = prompts x generations
    num_generations=args.num_generations,
    max_prompt_length=args.max_prompt_length,
    max_completion_length=max_completion_length,
    max_steps=args.max_steps,
    save_steps=args.save_steps,
    report_to="none",
    output_dir=str(args.out / "checkpoints"),
    epsilon_high=0.28,
    mask_truncated_completions=False,  # a cut-off completion scores 0 and counts
    seed=args.seed,
)
if fast:
    from vllm import SamplingParams

    if any(CHAIN_STEPS.values()):
        import importlib.util

        def _load(folder: str, name: str):  # two files named chain.py: load each by path
            spec = importlib.util.spec_from_file_location(f"{folder}_chain", Path(__file__).resolve().parents[1] / "envs" / folder / "chain.py")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return getattr(module, name)

        if args.game_chain_steps:
            GameChain = _load("tales_step", "GameChain")
        if args.lab_chain_steps:
            import sys

            sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "envs" / "lab_escape"))  # chain.py imports game.py
            Chain = _load("lab_escape", "Chain")
        chain_params = SamplingParams(temperature=0.6, top_p=0.95, max_tokens=args.chain_max_tokens)  # as in evaluation
    config_kwargs["vllm_sampling_params"] = SamplingParams(
        top_p=1.0, top_k=-1, seed=args.seed, stop=[tokenizer.eos_token], include_stop_str_in_output=True
    )
config_kwargs["chat_template_kwargs"] = {"enable_thinking": True}
# TRL's GRPOConfig changes between releases (and Unsloth adds fields to it): pass what this one has.
import dataclasses  # noqa: E402

known = {f.name for f in dataclasses.fields(GRPOConfig)}
skipped = sorted(k for k in config_kwargs if k not in known)
if skipped:
    print(f"GRPOConfig in trl has no field {skipped}: left out")
trainer = GRPOTrainer(model=model, processing_class=tokenizer, reward_funcs=[reward_fn],
                      args=GRPOConfig(**{k: v for k, v in config_kwargs.items() if k in known}),
                      train_dataset=dataset, callbacks=[TimeBudget()])
trainer.train()

adapter = args.out / "lora"
model.save_pretrained(str(adapter))
tokenizer.save_pretrained(str(adapter))
json.dump({"args": {k: str(v) for k, v in vars(args).items()}, "steps": trainer.state.global_step,
           "minutes": round((time.time() - state["start"]) / 60, 1), "signal": state["signal"],
           "log_history": trainer.state.log_history},
          open(args.out / "train_log.json", "w"), indent=1)
print(f"saved the LoRA adapter to {adapter} after {trainer.state.global_step} steps")
