#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""A program that wins Lab Escape using only what a player sees.

It sends commands and reads the replies. It never looks inside the game object, so a win is proof
that the game's text holds everything needed: the verbs (from `help`), the map, every given, and
enough machine readings to tell the rule. It tests each machine twice, reads every note of a wing
before touching the dial, and does the arithmetic on its own.

    python solver.py --seeds 0-499 --doors 2 --steps 4      # prove a range of games solvable
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import deque
from fractions import Fraction
from pathlib import Path
from typing import Callable

sys.path.insert(0, str(Path(__file__).parent))
from game import OPPOSITE, Game, GameConfig  # noqa: E402


class SolverError(Exception):
    pass


def parse_room(text: str) -> dict:
    block = text[text.rindex("-= "):]
    name = re.match(r"-= (.+?) =-", block).group(1)
    seen = re.search(r"You see: (.+)\.", block)
    things = re.split(r", | and ", seen.group(1)) if seen else []
    exits = re.search(r"Exits: (.+)\.", block).group(1)
    locked = re.search(r"The (\w+) door is locked", block)
    return {
        "name": name,
        "things": [re.sub(r"^an? ", "", t) for t in things],
        "exits": [] if exits == "none" else exits.split(", "),
        "locked": locked.group(1) if locked else None,
    }


def parse_modifier(body: str) -> tuple:
    for pattern, name in (
        (r"half speed|half as far", "half"),
        (r"double speed|twice as far", "double"),
        (r"needs (\d+) hours? to warm up|Take (\d+) off", "minus"),
        (r"loaded (\d+) hours? before|Add (\d+) to", "plus"),
    ):
        m = re.search(pattern, body)
        if m:
            amount = next((int(g) for g in m.groups() if g), 2)
            return name, amount
    raise SolverError(f"unreadable maintenance notice: {body}")


def solve(intro: str, send: Callable[[str], str], max_commands: int = 400) -> list[str]:
    """Play one game to the end. Returns the commands sent."""
    commands: list[str] = []
    facts = {"start": {}, "input": {}, "modifier": {}, "divisor": {}, "readings": {}, "sample": {}}
    graph: dict[str, dict[str, str]] = {}  # room -> direction -> room
    tried: set[tuple[str, str]] = set()

    def do(command: str) -> str:
        if len(commands) >= max_commands:
            raise SolverError("too many commands")
        commands.append(command)
        return send(command)

    text = do("help")
    read = re.search(r"^\s*(\w+) <thing>", text, re.M).group(1)
    test = re.search(r"^\s*(\w+) <machine> <number>", text, re.M).group(1)
    dial = re.search(r"^\s*(\w+) <number>\s", text, re.M).group(1)

    def learn(text: str) -> None:
        for kind, pattern in (("start", r"((?:Bay|Line) \d+) log: the culture was seeded with (\d+) cells"),
                              ("input", r"((?:Bay|Line) \d+) (?:schedule: incubation runs for|worksheet: the working valve setting is) (\d+)"),
                              ("divisor", r"((?:Bay|Line) \d+) dial: .*One (?:flask holds|mark is) (\d+)")):
            m = re.search(pattern, text)
            if m:
                facts[kind][m.group(1)] = int(m.group(2))
        m = re.search(r"Maintenance notice for ((?:Bay|Line) \d+): (.*)", text)
        if m:
            facts["modifier"][m.group(1)] = parse_modifier(m.group(2))
        m = re.search(r"The (Bay \d+) incubator runs a test culture: (\d+) cells at the start, (\d+) cells after (\d+) h", text)
        if m:
            facts["sample"][m.group(1)] = int(m.group(2))
            facts["readings"].setdefault(m.group(1), {})[int(m.group(4))] = int(m.group(3))
        m = re.search(r"The (Line \d+) pump runs at valve setting (\d+): the gauge shows (\d+) kPa", text)
        if m:
            facts["readings"].setdefault(m.group(1), {})[int(m.group(2))] = int(m.group(3))

    def answer(label: str) -> int:
        y1, y2 = facts["readings"][label][1], facts["readings"][label][2]
        u = Fraction(facts["input"][label])
        if label in facts["modifier"]:
            name, d = facts["modifier"][label]
            u = {"half": u / 2, "double": u * 2, "minus": u - d, "plus": u + d}[name]
        if label.startswith("Bay"):
            s, start = facts["sample"][label], facts["start"][label]
            if y2 - y1 == y1 - s:
                y = start + (y1 - s) * u
            elif y2 * s == y1 * y1:
                y = start * Fraction(y1, s) ** int(u)
            else:
                raise SolverError("the incubator follows neither rule")
        elif y2 == 2 * y1:
            y = y1 * u
        elif y1 == 2 * y2:
            y = Fraction(y1) / u
        else:
            raise SolverError("the pump follows neither rule")
        y = y / facts["divisor"].get(label, 1)
        if y.denominator != 1:
            raise SolverError("the answer is not a whole number")
        return int(y)

    state = {"room": parse_room(intro), "door": None}

    def explore() -> None:
        """Depth-first walk of everything reachable, reading and testing on the way."""
        room = state["room"]
        here = room["name"]
        graph.setdefault(here, {})
        for thing in room["things"]:
            if thing in ("incubator", "pump"):
                for n in (1, 2):
                    learn(do(f"{test} {thing} {n}"))
            else:
                learn(do(f"{read} {thing}"))
        if room["locked"]:
            plaque = do(f"{read} door")
            state["door"] = (here, room["locked"], re.search(r'"((?:Bay|Line) \d+)\.', plaque).group(1))
        for d in room["exits"]:
            if (here, d) in tried:
                continue
            tried.add((here, d))
            state["room"] = parse_room(do(f"go {d}"))
            there = state["room"]["name"]
            graph[here][d] = there
            graph.setdefault(there, {})[OPPOSITE[d]] = here
            tried.add((there, OPPOSITE[d]))
            explore()
            state["room"] = parse_room(do(f"go {OPPOSITE[d]}"))

    def walk_to(target: str) -> None:
        start = state["room"]["name"]
        prev, queue = {start: None}, deque([start])
        while queue:
            r = queue.popleft()
            for d, nxt in graph[r].items():
                if nxt not in prev:
                    prev[nxt] = (r, d)
                    queue.append(nxt)
        path = []
        while prev[target]:
            target, d = prev[target]
            path.append(d)
        for d in reversed(path):
            state["room"] = parse_room(do(f"go {d}"))

    while True:
        state["door"] = None
        explore()
        if state["door"] is None:
            raise SolverError("no locked door found")
        door_room, direction, label = state["door"]
        walk_to(door_room)
        reply = do(f"{dial} {answer(label)}")
        if "You escaped" in reply:
            return commands
        if "unlocks" not in reply:
            raise SolverError(f"the dial refused the computed answer: {reply}")
        # the room on the other side is new: step through, and never walk back from there
        tried.add((door_room, direction))
        state["room"] = parse_room(do(f"go {direction}"))
        graph[door_room][direction] = state["room"]["name"]
        graph.setdefault(state["room"]["name"], {})[OPPOSITE[direction]] = door_room
        tried.add((state["room"]["name"], OPPOSITE[direction]))


def solve_game(cfg: GameConfig) -> tuple[list[str], Game]:
    game = Game(cfg)
    commands = solve(game.intro(), lambda c: game.step(c).observation)
    return commands, game


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", default="0-99", help="a range like 0-99")
    for knob, default in (("doors", 1), ("steps", 3), ("spread", 2), ("distractors", 2)):
        ap.add_argument(f"--{knob}", type=int, default=default)
    ap.add_argument("--rule", default="mixed")
    ap.add_argument("--verbs", default="lab")
    a = ap.parse_args()
    lo, hi = (int(x) for x in a.seeds.split("-"))
    lengths = []
    for seed in range(lo, hi + 1):
        cfg = GameConfig(seed, a.doors, a.steps, a.rule, a.spread, a.distractors, a.verbs)
        commands, game = solve_game(cfg)
        m = game.metrics()
        if not (m["won"] and m["first_try_correct"] == cfg.doors and abs(m["norm_score"] - 1) < 1e-9):
            raise SystemExit(f"NOT SOLVED: {cfg}")
        lengths.append(len(commands))
    print(f"solved {len(lengths)} of {len(lengths)} games on the first try; commands per game: "
          f"min {min(lengths)}, mean {sum(lengths) / len(lengths):.1f}, max {max(lengths)}")


if __name__ == "__main__":
    main()
