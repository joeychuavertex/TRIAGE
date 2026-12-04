# TRIAGE

**T**argeted **R**einforcement from **I**dentified f**A**ilures via **G**enerated **E**nvironments.

TRIAGE benchmarks a language model, analyses its failures, maps them to capabilities, builds environments that
train those capabilities, and trains the model with Group Relative Policy Optimisation (GRPO). The trained model
is benchmarked again with the same protocol, and the final model is validated on held-out data.

## The loop

![The TRIAGE loop: benchmark model, failure analysis, capability mapping, environments and train model, with held-out validation and a planned test outside the loop](plan_setup.png)

| Step | What it does | Code |
|---|---|---|
| 1. Benchmark model | Qwen3-8B (vLLM on one H100, thinking on) plays GPQA Diamond (198 questions × 8 repeats) and TALES (122 games × 5 repeats) | `scripts/00_serve_qwen3_8b.sh`, `scripts/01_eval_gpqa.sh`, `scripts/01b_eval_tales.sh` |
| 2. Failure analysis | BLADE, the NeMo Gym analysis skill, reads the scored rollouts and reports failure modes and likely causes | `scripts/02a_blade.sh`, `scripts/02b_analyze.sh`, `scripts/02c_analyze_tales.sh`, `analysis/` |
| 3. Capability mapping | Each failure maps to a target capability with a training priority. The priorities set the training plan | `scripts/03_capabilities.sh`, `analysis/capability_map.py` |
| 4. Environments | **Develop new:** Lab Escape, a text game built for the target capabilities. **Use existing:** Reasoning Gym. Programmatic verifiers score the rollouts, and a scripted solver (the oracle) shows the new games can be solved | `envs/lab_escape/`, `scripts/04c_lab_escape.sh`, `scripts/04b_reasoning_gym.sh` |
| 5. Train model | GRPO with Unsloth and LoRA. Group-relative advantages guide the policy updates. Then re-benchmark with the same protocol | `unsloth/`, `scripts/05_train_grpo.sh`, `scripts/05m_mix_grpo_cycle.sh` |

Outside the loop:

| Step | What it does | Code |
|---|---|---|
| Held-out validation | The final model (merged LoRA) plays unseen TALES instances and answers GPQA Extended minus Diamond (348 questions) | `SET=dev scripts/01b_eval_tales.sh`, `scripts/01d_eval_gpqa_dev.sh`, `report_latex/reproduce_tales.py` |
| Test (planned) | Untouched data, run once after the checkpoint is frozen | not run yet |

## Which results come from which part

Lab Escape and Reasoning Gym were used in the pilot passes of the loop. The pilot models learned Lab Escape's
commands but almost never solved the calculation. The main run therefore uses TALES itself as the step 4
environment: it replays TALES training states and scores each candidate command over the next four moves
(`envs/tales_step/`, `scripts/05g_game_grpo_cycle.sh`). The results below come from that run.

## Results

On unseen instances of 68 TALES games, with 660 episodes per model:

| Metric (%) | Base | Game SFT | Game GRPO | GRPO change [paired 95% CI] |
|---|---:|---:|---:|---|
| Peak score | 32.71 | 32.40 | 33.93 | +1.22 [-1.25, +3.76] |
| Win rate | 23.00 | 22.59 | 23.86 | +0.86 [-1.84, +3.68] |
| Regex rejection | 56.99 | 55.87 | 52.33 | -4.66 [-6.54, -2.85] |

- Replies matching the rejection pattern fell by 4.66 percentage points. ScienceWorld accounts for 77% of the decline.
- Changes in peak score, win rate and GPQA development accuracy were inconclusive.
- Terminal losses rose from 190 to 215 of 660 episodes.
- Each condition has one training run. The intervals show variation across games, not across training seeds.

## Reproduce the results without a GPU

```bash
python3 report_latex/reproduce_tales.py
python3 report_latex/reproduce_tales.py --figure deltas.png   # also draws the changes with their intervals (needs matplotlib)
```

This prints the table above, the ScienceWorld analysis and the per-framework breakdown from
[report_latex/tales_dev_per_game.csv](report_latex/tales_dev_per_game.csv). Other analyses need the raw
rollouts, which are not in the repository.

## Play Lab Escape

```bash
python3 envs/lab_escape/play.py                # play a game in the terminal
python -m pytest -q envs/lab_escape/tests      # game, solver and server tests (needs pytest)
```

[envs/lab_escape/README.md](envs/lab_escape/README.md) describes the game, the solver and the reward.

## Full run

The full run needs one H100 GPU (80 GB) and at least 300 GB of disk. We used NVIDIA Brev, with
**NeMo Gym v0.7.0**, vLLM, Unsloth and `Qwen/Qwen3-8B`. We also used Hugging Face token that has accepted the
terms of `Idavidrein/gpqa`, because GPQA is gated.

Run everything from the repository root on the GPU box.

```bash
export HF_TOKEN=hf_...
bash brev/setup_eval_box.sh                               # NeMo Gym, vLLM, model weights, env.yaml
tmux new -d -s vllm 'bash scripts/00_serve_qwen3_8b.sh'   # wait until port 10240 answers

# 1. Benchmark model
RUN=base bash scripts/01_eval_gpqa.sh                     # GPQA Diamond, 198 questions x 8 repeats
RUN=base bash scripts/01b_eval_tales.sh                   # TALES, 122 games x 5 repeats

# 2. Failure analysis
RUN=base bash scripts/02b_analyze.sh                      # GPQA failure labels
RUN=base bash scripts/02c_analyze_tales.sh                # TALES scores and failure labels
bash scripts/02a_blade.sh package                         # BLADE package; a coding agent then writes the failure report
bash scripts/02a_blade.sh validate

# 3. Capability mapping
RUN=base bash scripts/03_capabilities.sh                  # -> results/base/plan/plan.md, the training plan

# 4. Environments
RUN=base bash scripts/04b_reasoning_gym.sh                # use existing: Reasoning Gym tasks from the plan
RUN=base bash scripts/04c_lab_escape.sh                   # develop new: Lab Escape tests, oracle check, training rows

# 5. Train model, then re-benchmark with the same protocol
bash scripts/05_train_grpo.sh setup              # once: Python environment with Unsloth
bash scripts/05_train_grpo.sh data               # pick the prompts from the step 4 rows
RUN=base bash scripts/01c_eval_reasoning_gym.sh           # base model on Reasoning Gym, for the comparison
bash scripts/05m_mix_grpo_cycle.sh                         # GRPO on the Lab Escape and Reasoning Gym mix, then re-benchmark
RUN=base SET=train bash scripts/01b_eval_tales.sh         # base-model episodes on the TALES training instances
RUN=game_grpo bash scripts/05g_game_grpo_cycle.sh         # GRPO on replayed TALES states (the main run)
RUN=sci_grpo  bash scripts/05s_sci_grpo_cycle.sh          # GRPO on science questions outside GPQA

# Held-out validation (outside the loop)
RUN=base SET=dev bash scripts/01b_eval_tales.sh           # unseen TALES instances, base model
RUN=base bash scripts/01d_eval_gpqa_dev.sh                # GPQA Extended minus Diamond, base model
```

The cycle scripts run unattended and write their progress to `results/<RUN>/cycle.log`. The two GRPO cycles for
TALES and science also run the held-out validation for the trained model. The base-model validation runs must
finish before them, because they compare against it.

The game SFT baseline has no cycle script. Its steps are:

```bash
python unsloth/build_game_sft.py --rollouts results/base/tales_train.jsonl \
  --inputs results/base/tales_train_materialized_inputs.jsonl --out data/game_sft/train.jsonl
python unsloth/train_sft.py --data data/game_sft/train.jsonl --out ~/ckpt/game_sft
python unsloth/merge_lora.py --adapter ~/ckpt/game_sft/lora --out ~/ckpt/game_sft/merged
```

Then serve the merged model and run the development evaluation as for the base model.

## Repository layout

```
report_latex/        the per-game results and the script that reproduces the results table
analysis/            failure analysis for GPQA and TALES, the capability weights, BLADE prompts
envs/lab_escape/     the new environment: game, generator, scripted solver (oracle), NeMo Gym server, tests
envs/tales_step/     service that replays a TALES state and scores one candidate command
unsloth/             GRPO and SFT training, dataset builders, LoRA merge
scripts/             numbered pipeline steps
brev/                machine specification and setup scripts
configs/             env.yaml template for NeMo Gym
tests/               CPU-only pipeline tests
```

## Data and benchmark policy

- `results/` and `data/` are not in the repository. Raw GPQA rollouts stay private so that the gated questions
  do not leak into future training data. Only aggregate GPQA scores are published.
- `analysis/gpqa_domains.csv` holds question IDs and domain labels, with no question text.
- No GPQA question is used for training. The science GRPO pool was checked for exact overlap with both GPQA sets.
