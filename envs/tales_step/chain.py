# SPDX-License-Identifier: Apache-2.0
"""Scoring one TALES move by what follows it. Talks to envs/tales_step/server.py; needs only `requests`.

`GameChain` puts a game at the point a training row describes, applies the reply being trained, lets a
policy play up to `horizon` more moves, and returns

    valid_bonus * [the trained command was accepted and is not a repeat]
    + min(1, gain_scale * (g0 + gamma * g1 + gamma^2 * g2 + ...))

where g_i is the rise of the game's score (as a share of its maximum) at move i. The first term pays for
commands the game understands, which is where the base model loses about half of its moves; the second
pays for progress, and is the larger one whenever there is any.
A trained reply that never leaves its reasoning (cut off, no command) scores 0 and ends the chain.
"""

from __future__ import annotations

import re

import requests

REJECTED = re.compile(  # = analysis/analyze_tales.py
    r"^(nothing happens|no known action matches|unknown action|that's not a verb i recogni[sz]e|i beg your pardon|"
    r"you can't see any such thing|i don't know the word|i don't understand|you used the word .* in a way|"
    r"that sentence isn't one i recogni[sz]e|i only understood you as far as|you can't use multiple objects|"
    r"ambiguous request)",
    re.IGNORECASE,
)


def clean_command(reply: str) -> str | None:
    """The command in a reply as the evaluation agent would send it; None when the reasoning never ended."""
    text = reply.replace("<|im_end|>", "").replace("<|endoftext|>", "")
    if "</think>" in text:
        return text.rsplit("</think>", 1)[1].strip()
    if "<think>" in text:
        return None
    return text.strip()


class GameChain:
    def __init__(self, row: dict, url: str, gamma: float = 0.85, horizon: int = 4,
                 valid_bonus: float = 0.1, gain_scale: float = 2.0, timeout: float = 300.0):
        self.url, self.timeout = url.rstrip("/"), timeout
        self.gamma, self.horizon, self.valid_bonus, self.gain_scale = gamma, horizon, valid_bonus, gain_scale
        self.messages = [{"role": m["role"], "content": m["content"]} for m in row["responses_create_params"]["input"]]
        self.recent = [c.lower() for c in row["commands"][-2:]]
        game = row["game"]
        body = self._post("/open", {"framework": game["framework"], "task_no": game["task_no"], "split": game["split"],
                                    "seed": game["seed"], "commands": row["commands"]})
        self.sid, self.score, self.over = body["sid"], body["score"], body["done"]
        # the game must be where the prompt says it is, or the reward is for another situation
        self.state_matches = body["observation"].strip() == self.messages[-1]["content"].strip()
        self.steps: list[dict] = []  # one move each; steps[0] is the trained reply
        self.gain = 0.0  # discounted
        self.valid = False
        self.stopped = False

    def _post(self, path: str, body: dict) -> dict:
        reply = requests.post(self.url + path, json=body, timeout=self.timeout)
        if reply.status_code != 200:
            # A game that does not answer must stop the run: a silent 0.0 would be trained on as a real reward.
            raise RuntimeError(f"TALES step server {path}: HTTP {reply.status_code} {reply.text[:300]}")
        return reply.json()

    @property
    def done(self) -> bool:
        return self.stopped or self.over or len(self.steps) > self.horizon

    def stop(self) -> None:
        self.stopped = True

    def advance(self, reply: str) -> None:
        if self.done:
            return
        command = clean_command(reply)
        first = not self.steps
        if command is None:
            if first:
                self.steps.append({"command": None, "outcome": "no_command", "gain": 0.0})
                self.stopped = True
                return
            command = ""  # a follow-up without a command: the agent would send an empty line
        body = self._post("/step", {"sid": self.sid, "command": command})
        gain = max(0.0, body["score"] - self.score)
        rejected = not command or bool(REJECTED.match(body["observation"].strip()))
        repeat = command.lower() in self.recent[-2:]
        outcome = "progress" if gain > 0 else "rejected" if rejected else "repeat" if repeat else "accepted"
        if first:
            self.valid = not rejected and not repeat
        self.gain += self.gamma ** len(self.steps) * gain
        self.steps.append({"command": command, "outcome": outcome, "gain": round(gain, 4)})
        self.score, self.over = body["score"], body["done"]
        self.recent.append(command.lower())
        self.messages += [{"role": "assistant", "content": command}, {"role": "user", "content": body["observation"]}]

    def close(self) -> None:
        try:
            requests.post(self.url + "/close", json={"sid": self.sid}, timeout=60)
        except requests.exceptions.RequestException:
            pass  # the server closes idle sessions itself

    @property
    def total(self) -> float:
        return self.valid_bonus * self.valid + min(1.0, self.gain_scale * self.gain)

    def summary(self) -> dict:
        first = self.steps[0] if self.steps else {"outcome": "invalid_state", "gain": 0.0}
        return {
            "reward": round(self.total, 6), "first_reward": first["gain"], "outcome": first["outcome"],
            "chain": [s["outcome"] for s in self.steps[1:]], "won": self.score >= 1.0,
            "state_matches": self.state_matches, "score": round(self.score, 4),
        }
