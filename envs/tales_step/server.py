#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""A TALES game at any point of an episode, over HTTP. For training on single game moves.

Run it with the Python of NeMo Gym's `tales` server (it has tale-suite and the game engines):

    ~/Gym/resources_servers/tales/.venv/bin/python envs/tales_step/server.py --port 11200

    POST /open  {"framework", "task_no", "split", "seed", "commands": [...]}
                starts the game, replays `commands`, and returns
                {"sid", "observation", "score", "done", "trace": [{"observation", "score"}, ...]}
                (trace[0] is the start of the game, trace[i] the state after commands[i-1])
    POST /step  {"sid", "command"}  ->  {"observation", "score", "done"}
    POST /close {"sid"}

`score` is the highest score reached so far as a share of the game's maximum (0..1), the number TALES
reports for an episode. The instance and the scoring are those of the patched Gym server
(scripts/patch_tales.py), so a state here is the state the evaluation agent would be in.
Sessions idle for 15 minutes are closed.
"""

from __future__ import annotations

import argparse
import asyncio
import functools
import importlib
import time
import uuid
from concurrent.futures import ThreadPoolExecutor

import gymnasium as gym
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

_GAME_THREAD = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tales-game")  # TextWorld is not thread-safe
_POOL = ThreadPoolExecutor(max_workers=64, thread_name_prefix="tales-java")
_OWN_PROCESS = ("textworld_express", "scienceworld")  # one Java process per game
_CUMULATIVE = ("textworld", "jericho", "alfworld")  # step() returns the running total, not the gain
IDLE_SECONDS = 900

app = FastAPI()
sessions: dict[str, "Session"] = {}


class Session:
    def __init__(self, framework: str, task_no: int, split: str, seed: int):
        module = importlib.import_module(f"tales.{framework}")
        envs = (getattr(module, "train_environments", None) or module.environments) if split == "train" else module.environments
        task = envs[task_no]
        kwargs = {"disable_env_checker": True, "admissible_commands": False}
        if framework == "scienceworld":
            kwargs["split"] = split
        self.framework = framework
        self.env = gym.make(id=f"tales/{task[0]}-{task[1]}", **kwargs)
        self.observation, _ = self.env.reset(seed=seed)
        self.last = self.total = self.best = 0.0
        self.scale = 1.0
        self.done = False
        self.used = time.time()

    def step(self, command: str) -> None:
        self.used = time.time()
        if self.done:
            return
        obs, score, done, info = self.env.step(command)
        gain = float(score - self.last) if self.framework in _CUMULATIVE else float(score)
        self.last = float(score)
        self.total += gain
        self.best = max(self.best, self.total)
        # TextWorld Express rewards are on a 0..1 scale; its max_score of 100 is for a rescaled copy
        self.scale = 1.0 if self.framework == "textworld_express" else float((info or {}).get("max_score") or 1.0)
        self.observation, self.done = obs, bool(done)

    @property
    def score(self) -> float:
        return max(0.0, min(1.0, self.best / self.scale))

    def state(self) -> dict:
        return {"observation": self.observation, "score": self.score, "done": self.done}

    def close(self) -> None:
        try:
            self.env.close()
        except Exception:
            pass


async def run(framework: str, fn, *args):
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(_POOL if framework in _OWN_PROCESS else _GAME_THREAD, functools.partial(fn, *args))


class Open(BaseModel):
    framework: str
    task_no: int
    split: str
    seed: int
    commands: list[str] = []


class Step(BaseModel):
    sid: str
    command: str


class Close(BaseModel):
    sid: str


def _open(req: Open) -> tuple[Session, list[dict]]:
    s = Session(req.framework, req.task_no, req.split, req.seed)
    trace = [s.state()]
    for command in req.commands:
        s.step(command)
        trace.append(s.state())
    return s, trace


@app.post("/open")
async def open_(req: Open) -> dict:
    for sid in [k for k, s in sessions.items() if time.time() - s.used > IDLE_SECONDS]:
        old = sessions.pop(sid)
        await run(old.framework, old.close)
    try:
        s, trace = await run(req.framework, _open, req)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"could not start {req.framework} task {req.task_no}: {e!r}")
    sid = uuid.uuid4().hex
    sessions[sid] = s
    return {"sid": sid, **s.state(), "trace": trace}


@app.post("/step")
async def step(req: Step) -> dict:
    s = sessions.get(req.sid)
    if s is None:
        raise HTTPException(status_code=404, detail="no such session")
    try:
        await run(s.framework, s.step, req.command)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"the game failed on {req.command!r}: {e!r}")
    return s.state()


@app.post("/close")
async def close(req: Close) -> dict:
    s = sessions.pop(req.sid, None)
    if s is not None:
        await run(s.framework, s.close)
    return {"closed": s is not None, "open": len(sessions)}


@app.get("/health")
async def health() -> dict:
    return {"open": len(sessions)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=11200)
    a = ap.parse_args()
    uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="warning")
