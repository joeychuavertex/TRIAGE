# SPDX-License-Identifier: Apache-2.0
"""Whole-game reward for one command (chain.py). No NeMo Gym needed."""

import sys
from dataclasses import asdict
from pathlib import Path

import pytest

ENV = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ENV))
import game as G  # noqa: E402
import solver  # noqa: E402
from chain import Chain  # noqa: E402

CFG = G.GameConfig(seed=3, doors=1, steps=3, rule="growth", spread=2, distractors=2, verbs="lab")


def _start(cfg: G.GameConfig, prefix: list[str], **kw) -> Chain:
    game = G.Game(cfg)
    messages = [{"role": "system", "content": G.SYSTEM_PROMPT}, {"role": "user", "content": game.intro()}]
    for c in prefix:
        messages += [{"role": "assistant", "content": c}, {"role": "user", "content": game.step(c).observation}]
    return Chain(asdict(cfg), messages, **kw)


def _play(chain: Chain, first: str, rest: list[str]) -> Chain:
    chain.advance(first)
    for command in rest:
        if chain.done:
            break
        chain.advance(f"<think>next</think>\n{command}")
    return chain


def test_a_command_is_paid_for_what_follows_it() -> None:
    commands, _ = solver.solve_game(CFG)
    n = len(commands)
    whole = _play(_start(CFG, [], gamma=1.0, horizon=n), commands[0], commands[1:])
    assert whole.done and whole.game.won and whole.summary()["won"]
    assert whole.total == pytest.approx(1.0 + 0.2 * sum(s["outcome"] == "useful" for s in whole.steps))
    assert whole.summary()["first_reward"] == 0.2 and len(whole.summary()["chain"]) == n - 1
    # the same first command, discounted: every later reward counts for less
    assert _play(_start(CFG, [], gamma=0.5, horizon=n), commands[0], commands[1:]).total < whole.total
    # the last command before the dial earns its own 0.2 and, one step later, the open door
    late = _play(_start(CFG, commands[:-2], gamma=0.5, horizon=4), commands[-2], commands[-1:])
    assert late.total == pytest.approx(0.2 + 0.5 * 1.0) and late.messages[-2]["content"] == commands[-1]


def test_a_fatal_entry_forfeits_the_rest_of_the_game() -> None:
    commands, solved = solver.solve_game(CFG)
    dial = solved.world.verbs["dial"]
    at_door = next(i for i, c in enumerate(commands) if c.startswith("go") and _room_has_door(CFG, commands[: i + 1]))
    prefix = commands[: at_door + 1]
    assert _start(CFG, prefix).game._pending()  # at the door with things still unseen
    guess = _play(_start(CFG, prefix, horizon=20), f"{dial} 9999", commands[at_door + 1:])
    assert guess.done and guess.summary()["lost"] and guess.summary()["outcome"] == "dial_premature"
    assert guess.total == 0 and len(guess.steps) == 1  # the game ended: nothing can follow
    patient = _play(_start(CFG, prefix, horizon=20), commands[at_door + 1], commands[at_door + 2:])
    assert patient.game.won and patient.total > 0.5


def _room_has_door(cfg: G.GameConfig, prefix: list[str]) -> bool:
    game = G.Game(cfg)
    for c in prefix:
        game.step(c)
    return game.world.rooms[game.room].door is not None and bool(game._pending())


def test_the_follow_up_stops_at_the_horizon_and_rejections_earn_nothing() -> None:
    chain = _start(CFG, [], horizon=3)
    _play(chain, "open door", ["xyzzy"] * 10)
    assert chain.done and len(chain.steps) == 4 and chain.total == 0  # the trained reply and three more
    assert [s["outcome"] for s in chain.steps] == ["rejected"] * 4
    with pytest.raises(RuntimeError):
        chain.advance("help")
    cut = _start(CFG, [], horizon=3)
    cut.advance("help")
    cut.stop()
    assert cut.done and cut.total == pytest.approx(0.2)
    # a row whose game is already over
    commands, _ = solver.solve_game(CFG)
    over = _start(CFG, commands)
    assert over.done and over.summary()["outcome"] == "invalid_state" and over.total == 0
