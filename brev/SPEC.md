# Brev instance specification

One box runs every step: it serves Qwen3-8B for evaluation, and the same GPU trains the LoRA adapter while the
server is stopped.

| | `gpqa-eval` |
|---|---|
| Purpose | Serve Qwen3-8B with vLLM, run GPQA and TALES, BLADE and analysis, the environments, GRPO with Unsloth |
| GPU | 1 × H100 80GB |
| Brev filters | `--gpu-name H100 --min-vram 80 --min-disk 300` |
| Disk | ≥ 300 GB |
| CPU RAM | ≥ 64 GB |
| Software | Ubuntu 22.04/24.04, NVIDIA driver; `uv`, Python 3.13 (Gym), Python 3.12 environments for vLLM and Unsloth |
| Pinned code | NeMo Gym `v0.7.0` |
| Secrets | `HF_TOKEN` (GPQA is gated on Hugging Face) |

Always preview with `bash brev/create_instances.sh preview` or `brev search` before creating, and pick an exact
`--type` from the list if you want a specific provider. Measure wall-clock time on your own first run.

## Why this size

- **Evaluation:** Qwen3-8B in bf16 is about 16 GB of weights. The rest of the card is KV cache: GPQA in thinking
  mode routinely writes 10–30k tokens, and we run 64 sequences concurrently.
- **Training:** GRPO with a rank-32 LoRA adapter fits on the same card. The trainer generates with an in-process
  vLLM, so the evaluation server must be stopped first; the cycle scripts do this and restart it afterwards.
- **Credits:** Brev deletes the instance when credits run out. Copy `results/` off the box at each milestone.
