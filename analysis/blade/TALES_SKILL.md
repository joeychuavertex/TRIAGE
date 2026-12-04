---
name: tales-blade-analysis
description: >-
  Use when analyzing NeMo Gym TALES rollouts (tales resources server,
  gymnasium_agent; text-adventure games from TextWorld, TextWorld Express,
  ALFWorld, ScienceWorld and Jericho) to explain a score, compare two runs of a
  model, or decide what training intervention to try next. Extends the generic
  nemo-gym-blade-analysis skill with TALES' scoring, funnel, failure labels and
  evidence rules.
---

# TALES — BLADE analysis skill

## Overview

TALES is 122 text-adventure games from five frameworks: TextWorld (10 synthetic cooking games), TextWorld
Express (16 short synthetic tasks), ALFWorld (12 household tasks), ScienceWorld (30 elementary-science
experiments) and Jericho (54 human-written interactive-fiction games). A rollout is one **episode**: the model
reads an observation, writes one short command, reads the next observation, for up to 100 steps. The episode
ends early when the game is won or lost.

There is no verifier. The game gives points for progress. The TALES score of an episode is the highest score it
reached divided by the game's maximum (`info.norm_score`, 0 to 1). The benchmark score is the mean over repeats
and then over games. A **pass** is a win: `info.won` is true or `norm_score == 1`. Report both: the score is the
headline, and wins give pass@1, pass@k and the always / sometimes / never buckets.

Follow the generic `nemo-gym-blade-analysis` skill for report structure, evidence rules and the KG / UK / BI /
TI / IR / DA taxonomy. This file adds what is specific to TALES.

## Input schema

Each line of `rollouts/*.jsonl` is one episode:

- `_ng_task_index`, `_ng_rollout_index` — game and repeat ids. Join `_ng_task_index` to
  `sidecars/<run>_materialized_inputs.jsonl` for `framework` and `game`.
- `reward` — the sum of step rewards (the final cumulative game score, in the game's own units; it can be
  negative when the game ends with a penalty). Do not average it across games.
- `terminated` (the game ended the episode) and `truncated` (the step budget ran out)
- `info` — the last step's info: `norm_score`, `best_score`, `max_score`, `won`, `lost`, `step_count`, `moves`,
  and framework-specific fields
- `response.output[]` — the trajectory in order: for each step an optional `reasoning` item, one assistant
  `message` (the command), then a user `message` (the game's reply). The first observation is the last item of
  `responses_create_params.input`.
- `response.usage` — tokens summed over all steps

Sidecars: `sidecars/analysis_<run>/summary.json`, `per_game.csv` and `per_episode.csv` from
`analysis/analyze_tales.py`. Use the sidecar numbers instead of recounting by hand, and say so.

## Workflow funnel

Report the count and share of episodes that reach each stage:

1. **started** — a row exists for the (game, repeat) pair
2. **acted** — at least one non-empty command
3. **scored** — `best_score > 0`: the model made some progress
4. **half way** — `norm_score >= 0.5`
5. **won** — `info.won` or `norm_score == 1`

Report it per framework as well: the frameworks differ more from each other than tasks do within GPQA-style
benchmarks, and an overall funnel hides that.

## Failure taxonomy (TALES labels → BLADE codes)

`analyze_tales.py` gives each episode that did not win ONE outcome label. These say where the episode stopped.
The BLADE code says why, and needs the trajectory:

| outcome label | detection rule | likely BLADE code, to confirm by reading |
|---|---|---|
| `lost` | `terminated` without a win | BI when the game warned first or the task text ruled the action out; KG when nothing in the text could have told the model |
| `context_overflow` | the last three commands or more are empty | BI (the history outgrew the context): an agent-loop limit, not a game skill |
| `stuck_loop` | out of steps; at least half of the commands repeat one of the two before them | BI: ignores feedback, does not change strategy |
| `no_progress` | out of steps; score 0 | KG when the model never finds the game's verbs or goal; BI when it wanders |
| `partial_progress` | out of steps; some score | UK when other repeats of the same game get further or win; KG when every repeat stops at the same point |

Across repeats, add the task-level view:

- a game won in some repeats and not in others is `UK` unless the trajectories show a lucky win
- a game whose score varies across repeats without a win is still "sometimes" for training purposes: the
  reward has variance
- a game where every repeat ends at the same score with the same last obstacle is `KG`, or `TI` if the obstacle
  is the parser rejecting reasonable commands

Infrastructure failures (missing rows, a game that fails to launch, an empty `response.output`) are `IR` and are
excluded from model-quality claims. Commands that are empty because one thought hit the per-step token cap are
`BI`, and are counted separately from context overflow.

## Analysis workflow

1. **Deterministic metrics first.** Score and win rate per framework and overall; best-of-k score; buckets
   always / sometimes / never won; games with score variance; outcome-label counts and the score points each
   label accounts for; median steps and output tokens per step; share of empty commands.
2. **Trajectory reading.** For at least 5 sometimes-won games (or, where there are none in a framework, games
   with a large score spread), read one high and one low repeat side by side and name the step where they
   diverge. For at least 5 never-won games across at least 3 frameworks, read one episode in order and name the
   obstacle: an unknown verb, a forgotten earlier observation, a misread goal, a fatal action, a loop.
3. **Cross-run comparison.** Compare the two runs game by game, not only in aggregate: which frameworks gain
   from thinking, which lose, and whether the losses come from the step budget, the context, or the commands.
4. **Causal synthesis.** Say which failure modes are trainable by RL on verifiable multi-turn tasks (BI, UK)
   and which are not (KG needs knowledge of the game's conventions; TI needs harness repair). Estimate the
   score points per label as an upper bound.

## Evidence rules specific to TALES

- Cite `framework/game`, the repeat id and the step number. Quote commands and short game replies; do not
  paste whole Jericho transcripts.
- Read trajectories in order. A penalty at step 40 is not explained by a command at step 45.
- The score is the *highest* score reached. An episode that scores and then dies keeps its points, so "lost"
  and "scored" are not exclusive.
- TextWorld Express and ScienceWorld end the episode on a wrong final action. That is a `lost`, and it is often
  a single-step error after a correct episode: check the step before calling it a knowledge gap.
- Jericho games are long; 100 steps reach a small part of the maximum score even for a strong player. Judge
  Jericho by progress relative to the other run and to other repeats, not by wins.
- The history is the only memory. When a wrong command contradicts an observation from 30 steps earlier, say
  so, with both step numbers.

## Report template

Use the generic BLADE structure. Give the Aggregate Results and the Workflow Funnel per framework. In
**Recommendations**, map every recommendation to a label and a concrete intervention: environment (which games
or generators to train on, held out from these 122 episodes), agent loop (context, step budget), training knob,
harness repair, or "not addressable by RL".
