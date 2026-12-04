# SPDX-License-Identifier: Apache-2.0
"""Scoring a Lab Escape command by what follows it. No NeMo Gym needed.

`score_step` scores one command in a game that is already at some point (the one-decision reward of
app.py). `Chain` scores a command by the rest of the game: the command is applied, a policy keeps
playing for up to `horizon` more commands, and the reward is the discounted sum

    r0 + gamma * r1 + gamma^2 * r2 + ...

of the one-decision rewards along the way. A fatal dial entry ends the game, so it also forfeits
everything that could have followed; a note read now is paid again when it makes a later entry correct.
The policy is whatever writes the next reply for `Chain.messages` (the trainer uses the model itself).
"""

from __future__ import annotations

try:
    from .game import TRY_REWARDS, Event, Game, GameConfig, clean_command
except ImportError:  # run from this folder (tests, the generator, the Unsloth trainer)
    from game import TRY_REWARDS, Event, Game, GameConfig, clean_command


def score_step(game: Game, command: str, step_reward: float = 0.2) -> tuple[dict, Event]:
    """Apply one command to a game in progress and score it."""
    unseen = bool(game._pending())  # notes unread, rooms unvisited or the machine not tested twice
    event = game.step(command)
    out = {"slip": event.slip, "attempt": event.attempt}
    if event.door is not None:
        puzzle = game.world.puzzles[event.door]
        out |= {"puzzle_kind": puzzle.kind, "puzzle_family": puzzle.family}
    if event.kind.startswith("dial_") and unseen:
        # A guess. Even a lucky one earns nothing here, or one-decision training would pay for dialing early,
        # which is how whole games are lost. (Whole-episode scoring is unchanged: the door still opens.)
        return out | {"reward": 0.0, "outcome": "dial_premature"}, event
    if event.kind.startswith("dial_"):
        reward = TRY_REWARDS[event.attempt - 1] if event.kind == "dial_correct" else 0.0
        return out | {"reward": reward, "outcome": event.kind}, event
    if event.kind == "rejected":
        return out | {"reward": 0.0, "outcome": "rejected"}, event
    return out | {"reward": step_reward if event.useful else 0.0, "outcome": "useful" if event.useful else "not_useful"}, event


class Chain:
    """One game from a given point: the first reply is the one being trained, the rest is the follow-up."""

    def __init__(self, game_cfg: dict, messages: list[dict], step_reward: float = 0.2, gamma: float = 0.85, horizon: int = 8):
        self.game = Game(GameConfig.from_dict(game_cfg))
        self.messages = [{"role": m["role"], "content": m["content"]} for m in messages]
        for m in self.messages:
            if m["role"] == "assistant":
                self.game.step(clean_command(m["content"]))
        self.step_reward, self.gamma, self.horizon = step_reward, gamma, horizon
        self.total = 0.0
        self.steps: list[dict] = []  # one scored command each; steps[0] is the trained reply
        self.stopped = self.game.over  # a row whose game is already over scores 0

    @property
    def done(self) -> bool:
        return self.stopped or self.game.over or len(self.steps) > self.horizon

    def stop(self) -> None:
        self.stopped = True

    def advance(self, reply: str) -> dict:
        """Apply the next reply (reasoning and all, as the model wrote it) and add its discounted reward."""
        if self.done:
            raise RuntimeError("this chain is finished")
        command = clean_command(reply)
        result, event = score_step(self.game, command, self.step_reward)
        self.total += self.gamma ** len(self.steps) * result["reward"]
        self.steps.append(result | {"command": command})
        self.messages += [{"role": "assistant", "content": command}, {"role": "user", "content": event.observation}]
        return result

    def summary(self) -> dict:
        first = self.steps[0] if self.steps else {"reward": 0.0, "outcome": "invalid_state"}
        return {
            "reward": round(self.total, 6), "first_reward": first["reward"], "outcome": first["outcome"],
            "slip": first.get("slip"), "chain": [s["outcome"] for s in self.steps[1:]],
            "won": self.game.won, "lost": self.game.over and not self.game.won,
        }
