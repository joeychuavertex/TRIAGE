# SPDX-License-Identifier: Apache-2.0
"""The browser UI's server side: replaying a game and what it sends to the page. No NeMo Gym needed."""

import json
import sys
import threading
import urllib.error
import urllib.request
from dataclasses import asdict
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

ENV = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ENV))
import game as G  # noqa: E402
import solver  # noqa: E402
import ui  # noqa: E402

CFG = G.GameConfig(seed=11, doors=2, steps=4, spread=3, distractors=3)


def solver_commands(cfg: G.GameConfig) -> list[str]:
    game, sent = G.Game(cfg), []

    def send(command: str) -> str:
        sent.append(command)
        return game.step(command).observation

    solver.solve(game.intro(), send)
    assert game.won
    return sent


def test_replay_matches_the_game():
    commands = solver_commands(CFG)
    state = ui.play(asdict(CFG), commands)
    assert state["won"] and state["over"] and state["score"] == 1.0
    assert state["commands"] == commands
    assert len(state["transcript"]) == len(commands) + 1
    assert [d["answer"] for d in state["debrief"]["doors"]] == [p.answer for p in G.Game(CFG).world.puzzles]
    for door in state["debrief"]["doors"]:
        assert door["derivation"].endswith(f"= {door['answer']}.")


def test_nothing_secret_before_the_end():
    commands = solver_commands(CFG)
    game = G.Game(CFG)
    secrets = {name for p in game.world.puzzles for name in p.slips.values()} | {"exponential", "inverse", "answer"}
    for cut in (0, 1, len(commands) // 2, len(commands) - 1):
        state = ui.play(asdict(CFG), commands[:cut])
        assert not state["over"] and "debrief" not in state
        text = json.dumps(state)
        assert not any(s in text for s in secrets)
        # the map holds only rooms the player has stood in
        assert len(state["rooms"]) <= cut + 1


def test_wrong_entries_and_commands_after_the_end():
    commands = solver_commands(G.GameConfig(seed=4))
    dial = commands[-1].split()[0]
    state = ui.play({"seed": 4}, commands[:-1] + [f"{dial} 0", f"{dial} 0", f"{dial} 0", "look", "look"])
    assert state["over"] and not state["won"]
    assert state["commands"][-1] == f"{dial} 0"  # commands after the end are dropped
    assert [e["outcome"] for e in state["doors"][0]["entries"]] == ["low"] * 3
    assert all(e["slip"] for e in state["debrief"]["doors"][0]["entries"])


def test_http_round_trip():
    server = ThreadingHTTPServer(("127.0.0.1", 0), ui.Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"

    def post(payload):
        req = urllib.request.Request(base + "/api/play", json.dumps(payload).encode(), {"Content-Type": "application/json"})
        return json.load(urllib.request.urlopen(req))

    try:
        assert b"Lab Escape" in urllib.request.urlopen(base + "/").read()
        state = post({"config": {"seed": 2, "verbs": "plain"}, "commands": ["help", "read nothing"]})
        assert state["help_seen"] and state["steps"] == 2 and state["transcript"][-1]["kind"] == "rejected"
        with pytest.raises(urllib.error.HTTPError) as bad:
            post({"config": {"doors": 9}})
        assert bad.value.code == 400
    finally:
        server.shutdown()
