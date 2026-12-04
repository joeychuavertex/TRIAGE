# SPDX-License-Identifier: Apache-2.0
"""The NeMo Gym server: whole episodes over /reset and /step, one decision over /verify."""

import asyncio
import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from nemo_gym.server_utils import ServerClient
from resources_servers.lab_escape.app import (
    LabEscapeResourcesServer,
    LabEscapeResourcesServerConfig,
    LabEscapeVerifier,
    LabEscapeVerifyRequest,
    prefix_commands,
)
from resources_servers.lab_escape.game import SYSTEM_PROMPT, Game, GameConfig

DATA = Path(__file__).resolve().parents[1] / "data"
CFG = {"seed": 3, "doors": 1, "steps": 3, "rule": "growth", "spread": 2, "distractors": 2, "verbs": "lab"}
PARAMS = {"input": [{"role": "system", "content": SYSTEM_PROMPT}]}


def _response(text: str) -> dict:
    message = {"id": "msg", "role": "assistant", "status": "completed", "type": "message",
               "content": [{"annotations": [], "text": text, "type": "output_text"}]}
    return {"id": "resp", "object": "response", "created_at": 0.0, "status": "completed", "output": [message],
            "model": "test", "parallel_tool_calls": False, "tool_choice": "auto", "tools": []}


def _solution(cfg: dict) -> list[str]:
    """Commands that win, found by trying the game from the inside (tests only)."""
    game = Game(GameConfig.from_dict(cfg))
    v, commands, seen = game.world.verbs, ["help"], set()

    def walk(room_id: int) -> None:
        seen.add(room_id)
        room = game.world.rooms[room_id]
        commands.extend(f"{v['read']} {n}" for n in room.notes)
        if room.device is not None:
            commands.extend(f"{v['test']} machine {n}" for n in (1, 2))
        for d, nxt in room.exits.items():
            if nxt not in seen:
                commands.append(f"go {d}")
                walk(nxt)
                commands.append(f"go {[k for k, r in game.world.rooms[nxt].exits.items() if r == room_id][0]}")

    walk(game.world.start)
    path, target = [], game.world.door_rooms[0]
    dist = game.world.distances(target)
    here = game.world.start
    while here != target:
        d, here = min(game.world.rooms[here].exits.items(), key=lambda kv: dist[kv[1]])
        path.append(f"go {d}")
    return commands + path + [f"{v['read']} plaque", f"{v['dial']} {game.world.puzzles[0].answer}"]


def _decision(prefix: list[str], reply: str, cfg: dict = CFG) -> dict:
    game = Game(GameConfig.from_dict(cfg))
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": game.intro()}]
    for c in prefix:
        messages += [{"role": "assistant", "content": c}, {"role": "user", "content": game.step(c).observation}]
    return {"responses_create_params": {"input": messages}, "response": _response(reply), "game": cfg}


def _verify(prefix: list[str], reply: str, cfg: dict = CFG):
    request = LabEscapeVerifyRequest.model_validate(_decision(prefix, reply, cfg))
    return asyncio.run(LabEscapeVerifier().verify(request))


@pytest.fixture
def client() -> TestClient:
    config = LabEscapeResourcesServerConfig(host="0.0.0.0", port=8080, entrypoint="", name="")
    server = LabEscapeResourcesServer(config=config, server_client=MagicMock(spec=ServerClient))
    return TestClient(server.setup_webserver())


def test_whole_episode_over_http(client: TestClient) -> None:
    reset = client.post("/reset", json={"responses_create_params": PARAMS, "game": CFG, "max_episode_steps": 80})
    assert reset.status_code == 200 and reset.json()["info"] == {"supports_explicit_close": True}
    assert "-= " in reset.json()["observation"]
    total, last = 0.0, None
    for command in _solution(CFG):
        step = client.post("/step", json={"responses_create_params": PARAMS, "response": _response(f"<think>ok</think>\n{command}")},
                           cookies=reset.cookies)
        assert step.status_code == 200
        last = step.json()
        total += last["reward"]
    assert last["terminated"] and not last["truncated"] and total == 1.0
    info = last["info"]
    assert info["won"] and info["norm_score"] == 1.0 and info["first_try_correct"] == 1 and info["game"] == CFG
    assert info["doors"][0]["entries"] == [{"value": Game(GameConfig.from_dict(CFG)).world.puzzles[0].answer, "outcome": "correct", "slip": None}]
    # the finished session is gone
    again = client.post("/step", json={"responses_create_params": PARAMS, "response": _response("look")}, cookies=reset.cookies)
    assert again.status_code == 400


def test_episode_is_truncated_at_the_row_limit_and_can_be_closed(client: TestClient) -> None:
    reset = client.post("/reset", json={"responses_create_params": PARAMS, "game": CFG, "max_episode_steps": 3})
    body = {"responses_create_params": PARAMS, "response": _response("open door")}
    steps = [client.post("/step", json=body, cookies=reset.cookies).json() for _ in range(3)]
    assert [s["truncated"] for s in steps] == [False, False, True] and not steps[-1]["terminated"]
    assert steps[-1]["info"]["rejected_commands"] == 3 and steps[-1]["info"]["norm_score"] == 0
    reset = client.post("/reset", json={"responses_create_params": PARAMS, "game": CFG})
    assert client.post("/close", json={}, cookies=reset.cookies).status_code == 200
    assert client.post("/step", json=body, cookies=reset.cookies).status_code == 400
    assert client.post("/reset", json={"responses_create_params": PARAMS, "game": {"steps": 9}}).status_code == 400


def test_one_decision_rewards() -> None:
    solution = _solution(CFG)
    to_dial, dial = solution[:-1], solution[-1]
    verb, answer = dial.split()[0], int(dial.split()[1])
    first = _verify(to_dial, f"<think>work it out</think>\n\n{dial}")
    assert (first.reward, first.outcome, first.attempt, first.command) == (1.0, "dial_correct", 1, dial)
    assert first.puzzle_kind == "growth"
    assert _verify(to_dial + [f"{verb} {answer - 1}"], dial).reward == 0.5
    assert _verify(to_dial + [f"{verb} {answer - 1}", f"{verb} {answer + 1}"], dial).reward == 0.25
    slip_value, slip_name = next(iter(Game(GameConfig.from_dict(CFG)).world.puzzles[0].slips.items()))
    wrong = _verify(to_dial, f"{verb} {slip_value}")
    assert wrong.reward == 0 and wrong.slip == slip_name and wrong.outcome in ("dial_wrong", "dial_fatal")
    assert _verify(to_dial, f"<think>ran out of budget {dial}").outcome == "rejected"
    assert _verify(to_dial, f"set {answer}").outcome == "rejected"  # an obvious verb, in a lab-verb game
    assert _verify(to_dial, "look").reward == 0
    assert (_verify([], "help").reward, _verify([], "help").outcome) == (0.2, "useful")
    assert _verify(["help"], "help").outcome == "not_useful"
    over = _verify(to_dial + [dial], "look")
    assert (over.reward, over.outcome) == (0.0, "invalid_state")


def test_verify_over_http_and_bad_rows(client: TestClient) -> None:
    solution = _solution(CFG)
    ok = client.post("/verify", json=_decision(solution[:-1], solution[-1]))
    assert ok.status_code == 200 and ok.json()["reward"] == 1.0 and ok.json()["game"] == CFG
    assert client.post("/verify", json=_decision([], "help") | {"game": {"seed": 1, "doors": 7}}).status_code == 400
    assert client.post("/seed_session", json={"responses_create_params": PARAMS}).status_code == 200


def test_prefix_commands_reads_the_prompt() -> None:
    messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "o"},
                {"role": "assistant", "content": "<think>x</think>go north"},
                {"role": "user", "content": "o"}, {"role": "assistant", "content": [{"type": "output_text", "text": "help"}]}]
    assert prefix_commands(messages) == ["go north", "help"]
    assert prefix_commands("just a string") == []


def test_example_data_is_valid(client: TestClient) -> None:
    episodes = [json.loads(l) for l in open(DATA / "example.jsonl")]
    decisions = [json.loads(l) for l in open(DATA / "example_decisions.jsonl")]
    assert len(episodes) >= 5 and len(decisions) >= 5
    for row in episodes:
        assert client.post("/reset", json=row).status_code == 200
    for row in decisions:
        reply = client.post("/verify", json=row | {"response": _response("help")})
        assert reply.status_code == 200 and reply.json()["outcome"] != "invalid_state"


def test_a_dial_entry_before_everything_is_seen_earns_nothing() -> None:
    """One-decision training must not pay for guessing: a dial entry made while notes are unread or the
    machine is untested scores 0 even when the number is right. Whole episodes still open the door."""
    found = 0
    for seed in range(12):
        cfg = dict(CFG, seed=seed)
        solution = _solution(cfg)
        to_dial, dial = solution[:-1], solution[-1]
        for k in range(len(to_dial)):
            game = Game(GameConfig.from_dict(cfg))
            for c in to_dial[:k]:
                game.step(c)
            if game.world.rooms[game.room].door is None or not game._pending():
                continue
            early = _verify(to_dial[:k], dial, cfg=cfg)
            if early.outcome == "rejected":  # a lab-verb game before `help`
                continue
            assert (early.reward, early.outcome) == (0.0, "dial_premature")
            assert game.step(dial).kind == "dial_correct"  # the game itself is unchanged
            found += 1
            break
        ready = _verify(to_dial, dial, cfg=cfg)
        assert (ready.reward, ready.outcome) == (1.0, "dial_correct")
    assert found >= 3
