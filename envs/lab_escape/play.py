#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Play Lab Escape in the terminal, or watch the solver play it. No NeMo Gym needed.

    python play.py                              # play seed 0 with the default knobs
    python play.py --seed 7 --steps 4 --doors 2 # another game
    python play.py --verbs plain                # read / test / set work without `help`
    python play.py --solve                      # watch the solver win it
    python play.py --reveal                     # print the answer and the value of every slip first

While playing: type a command and press Enter. `quit` stops. Each reply ends with what the game
recorded for that command: its kind, the reward, and the slip name for a wrong dial entry.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from game import Game, GameConfig  # noqa: E402
from solver import solve  # noqa: E402


def show(command: str, game: Game) -> str:
    event = game.step(command)
    tags = [event.kind]
    if event.reward:
        tags.append(f"reward +{event.reward:g}")
    if event.slip:
        tags.append(f"slip: {event.slip}")
    if event.useful and not event.kind.startswith("dial"):
        tags.append("useful")
    print(f"{event.observation}\n    [{', '.join(tags)}]\n")
    return event.observation


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=0)
    for knob, default in (("doors", 1), ("steps", 3), ("spread", 2), ("distractors", 2)):
        ap.add_argument(f"--{knob}", type=int, default=default)
    ap.add_argument("--rule", default="mixed", choices=("growth", "ratio", "mixed"))
    ap.add_argument("--verbs", default="lab", choices=("lab", "plain"))
    ap.add_argument("--solve", action="store_true", help="let the solver play")
    ap.add_argument("--reveal", action="store_true", help="print each door's answer and slip values first")
    a = ap.parse_args()
    game = Game(GameConfig(a.seed, a.doors, a.steps, a.rule, a.spread, a.distractors, a.verbs))

    if a.reveal:
        for i, p in enumerate(game.world.puzzles):
            print(f"door {i + 1} ({p.label}, {p.family}): answer {p.answer}; fatal above {4 * p.answer}")
            for value, name in sorted(p.slips.items()):
                print(f"    {value:>8}  {name}")
        print()
    print(game.intro() + "\n")

    if a.solve:
        def send(command: str) -> str:
            print(f"> {command}")
            return show(command, game)
        solve(game.intro(), send)
    else:
        while not game.over:
            try:
                command = input("> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if command in ("quit", "exit", "q"):
                break
            show(command, game)

    m = game.metrics()
    print(f"score {m['norm_score']:g} of 1 | doors opened {m['doors_solved']}/{len(m['doors'])} | "
          f"first-try correct {m['first_try_correct']} | commands {m['step_count']} | not understood {m['rejected_commands']}")
    for d in m["doors"]:
        entries = ", ".join(f"{e['value']} ({e['outcome']}{', ' + e['slip'] if e['slip'] else ''})" for e in d["entries"])
        print(f"  door {d['door'] + 1}: {entries or 'no dial entry'}")


if __name__ == "__main__":
    main()
