#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Write NeMo Gym input rows for Lab Escape.

    python generator.py episodes  --size 60   --seed 4 --output probe.jsonl
    python generator.py decisions --size 3000 --seed 1 --output train.jsonl [--rollouts played.jsonl]

``episodes``: one row per game, for whole-episode play (measuring).
``decisions``: one row per game state, for one-decision GRPO. The prompt holds the game so far; the
model answers with the next command. States come from four places:

    first_try        just before a door's first dial entry, with everything read and tested
    after_slip       the same, after one or two wrong entries. Each wrong entry is the value of a
                     named slip (wrong rule, ignored modifier, ...) and is followed by the gauge's reply
    explore          somewhere on the way: notes still unread, the machine not yet tested twice
    after_rejection  right after an obvious verb was refused ("I don't know the verb"), with or
                     without `help` having been read
    on_policy        (with --rollouts) a point in an episode the model itself played

Every row's game seed is ``seed * 1_000_000 + i``, so files written with different --seed never
share a game. Each knob takes a comma-separated list; a row draws one value from it.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from game import FATAL_FACTOR, PLAIN_VERBS, SYSTEM_PROMPT, Game, GameConfig, clean_command  # noqa: E402
from solver import solve_game  # noqa: E402

EPISODE_AGENT = "lab_escape_gymnasium_agent"
DECISION_AGENT = "lab_escape_simple_agent"
KNOBS = {"doors": "1", "steps": "2,3,4", "rule": "growth,ratio", "spread": "1,2,3", "distractors": "0,1,2,3", "verbs": "lab,plain"}
STATE_KINDS = {"first_try": 0.35, "after_slip": 0.25, "explore": 0.25, "after_rejection": 0.15}


def draw_config(rng: random.Random, seed: int, knobs: dict) -> GameConfig:
    pick = {k: rng.choice(v.split(",")) for k, v in knobs.items()}
    return GameConfig(seed, int(pick["doors"]), int(pick["steps"]), pick["rule"], int(pick["spread"]),
                      int(pick["distractors"]), pick["verbs"])


def episode_row(cfg: GameConfig) -> dict:
    commands, _ = solve_game(cfg)
    return {
        "game": asdict(cfg),
        "max_episode_steps": min(120, 2 * len(commands) + 10),
        "solver_commands": len(commands),
        "responses_create_params": {"input": [{"role": "system", "content": SYSTEM_PROMPT}]},
        "agent_ref": {"type": "responses_api_agents", "name": EPISODE_AGENT},
    }


def render(cfg: GameConfig, prefix: list[str]) -> tuple[list[dict], Game]:
    """The prompt for a game in progress: what the model saw and said, without its reasoning."""
    game = Game(cfg)
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": game.intro()}]
    for c in prefix:
        messages.append({"role": "assistant", "content": c})
        messages.append({"role": "user", "content": game.step(c).observation})
    return messages, game


def _dial_positions(cfg: GameConfig, commands: list[str]) -> list[int]:
    game, out = Game(cfg), []
    for i, c in enumerate(commands):
        if game.step(c).kind == "dial_correct":
            out.append(i)
    return out


def solver_state(rng: random.Random, cfg: GameConfig, kind: str) -> tuple[str, list[str]]:
    """A command prefix of the requested kind, built from the solver's own path."""
    commands, solved = solve_game(cfg)
    dials = _dial_positions(cfg, commands)
    door = rng.randrange(len(dials))
    verbs = solved.world.verbs
    if kind == "after_rejection" and cfg.verbs == "lab":
        # play without `help`, then try the obvious verb where the lab's own verb is needed
        path = commands[1:]
        spots = [i for i, c in enumerate(path) if c.split()[0] in verbs.values()]
        i = rng.choice(spots)
        action = next(a for a, v in verbs.items() if v == path[i].split()[0])
        obvious = " ".join([rng.choice(PLAIN_VERBS[action])] + path[i].split()[1:])
        return kind, path[:i] + [obvious] + (["help"] if rng.random() < 0.5 else [])
    if kind == "after_slip":
        puzzle = solved.world.puzzles[door]
        safe = sorted(v for v in puzzle.slips if v <= FATAL_FACTOR * puzzle.answer)
        if safe:
            wrong = rng.sample(safe, min(len(safe), rng.choice((1, 1, 2))))
            return kind, commands[: dials[door]] + [f"{verbs['dial']} {v}" for v in wrong]
        kind = "first_try"
    if kind == "first_try":
        return kind, commands[: dials[door]]
    start = dials[door - 1] + 1 if door else 0
    return "explore", commands[: rng.randrange(start, dials[door])]


def rollout_commands(row: dict) -> list[str]:
    out = []
    for item in (row.get("response") or {}).get("output") or []:
        if item.get("type") == "message" and item.get("role") == "assistant":
            content = item.get("content")
            text = content if isinstance(content, str) else "".join(c.get("text", "") for c in content or [])
            out.append(clean_command(text))
    return out


def decision_rows(size: int, seed: int, knobs: dict, rollouts: list[dict], on_policy_share: float,
                  kinds: dict | None = None) -> list[dict]:
    kinds = kinds or STATE_KINDS
    rng = random.Random(f"lab-escape-decisions:{seed}")
    played = [(r["info"]["game"], rollout_commands(r)) for r in rollouts if (r.get("info") or {}).get("game")]
    played = [(g, c) for g, c in played if c]
    rows, seen, i = [], set(), 0
    while len(rows) < size:
        i += 1
        if i > 50 * size + 1000:
            raise SystemExit(f"could only build {len(rows)} distinct states; lower --size or widen the knobs")
        if played and rng.random() < on_policy_share:
            game_cfg, commands = rng.choice(played)
            cfg, kind, prefix = GameConfig.from_dict(game_cfg), "on_policy", commands[: rng.randrange(len(commands))]
        else:
            cfg = draw_config(rng, seed * 1_000_000 + i, knobs)
            kind, prefix = solver_state(rng, cfg, rng.choices(list(kinds), list(kinds.values()))[0])
        key = (cfg, tuple(prefix))
        messages, game = render(cfg, prefix)
        if key in seen or game.over:
            continue
        seen.add(key)
        door = game.current_door()
        puzzle = game.world.puzzles[door]
        rows.append({
            "game": asdict(cfg),
            "state_kind": kind,
            "metadata": {"door": door, "entries_so_far": game.doors[door]["tries"], "puzzle_kind": puzzle.kind,
                         "puzzle_family": puzzle.family, "steps": cfg.steps, "prior_commands": len(prefix)},
            "responses_create_params": {"input": messages},
            "agent_ref": {"type": "responses_api_agents", "name": DECISION_AGENT},
        })
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("episodes", "decisions"))
    ap.add_argument("--size", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--output", type=Path, required=True)
    for knob, default in KNOBS.items():
        ap.add_argument(f"--{knob}", default=default, help=f"comma-separated choices (default {default})")
    ap.add_argument("--rollouts", type=Path, help="decisions: whole-episode rollouts to take on_policy states from")
    ap.add_argument("--on-policy-share", type=float, default=0.5)
    ap.add_argument("--kinds", default=",".join(f"{k}={v}" for k, v in STATE_KINDS.items()),
                    help="decisions: weights of the solver-built state kinds, e.g. explore=0.5,first_try=0.2")
    a = ap.parse_args()
    knobs = {k: getattr(a, k) for k in KNOBS}
    if a.mode == "episodes":
        rng = random.Random(f"lab-escape-episodes:{a.seed}")
        rows = [episode_row(draw_config(rng, a.seed * 1_000_000 + i, knobs)) for i in range(a.size)]
    else:
        rollouts = [json.loads(l) for l in open(a.rollouts) if l.strip()] if a.rollouts else []
        kinds = {k: float(v) for k, v in (kv.split("=") for kv in a.kinds.split(","))}
        if set(kinds) - set(STATE_KINDS):
            raise SystemExit(f"--kinds: unknown {sorted(set(kinds) - set(STATE_KINDS))}; choose from {sorted(STATE_KINDS)}")
        rows = decision_rows(a.size, a.seed, knobs, rollouts, a.on_policy_share, kinds)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with open(a.output, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    kinds: dict[str, int] = {}
    for r in rows:
        kinds[r.get("state_kind", "episode")] = kinds.get(r.get("state_kind", "episode"), 0) + 1
    print(f"wrote {len(rows)} rows to {a.output}  {kinds}")


if __name__ == "__main__":
    main()
