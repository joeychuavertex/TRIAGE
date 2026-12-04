# SPDX-License-Identifier: Apache-2.0
"""The game, the solver and the data generator. No NeMo Gym needed."""

import importlib.util
import itertools
import sys
from dataclasses import asdict
from pathlib import Path

import pytest

ENV = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ENV))
import game as G  # noqa: E402
import solver  # noqa: E402

# under its own name: another environment in this repo also has a top-level `generator` module
_spec = importlib.util.spec_from_file_location("lab_escape_generator", ENV / "generator.py")
generator = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(generator)

GRID = list(itertools.product((1, 2, 3), (2, 3, 4), ("growth", "ratio", "mixed"), (1, 2, 3, 4), (0, 1, 2, 3), ("lab", "plain")))


def at_the_dial(cfg: G.GameConfig) -> tuple[G.Game, str]:
    """A fresh game, played by the solver up to (not including) its first dial entry."""
    commands, _ = solver.solve_game(cfg)
    game = G.Game(cfg)
    verb = game.world.verbs["dial"]
    for c in commands:
        if c.split()[0] == verb:
            break
        game.step(c)
    return game, verb


def test_same_config_same_game() -> None:
    cfg = G.GameConfig(seed=11, doors=2, steps=4)
    a, b = G.Game(cfg), G.Game(cfg)
    assert a.intro() == b.intro()
    assert solver.solve_game(cfg)[0] == solver.solve_game(cfg)[0]
    assert G.Game(G.GameConfig(seed=12, doors=2, steps=4)).world.puzzles != a.world.puzzles


def test_solver_wins_every_setting_on_the_first_try() -> None:
    """The solver sees only text, so this proves each game holds all it takes to solve it."""
    for doors, steps, rule, spread, distractors, verbs in GRID:
        for seed in range(2):
            cfg = G.GameConfig(seed, doors, steps, rule, spread, distractors, verbs)
            commands, game = solver.solve_game(cfg)
            m = game.metrics()
            assert m["won"] and m["first_try_correct"] == doors and m["norm_score"] == pytest.approx(1.0), cfg
            assert len(commands) <= generator.episode_row(cfg)["max_episode_steps"]


def test_every_slip_gives_its_own_number_and_is_labelled() -> None:
    names = set()
    for seed in range(150):
        cfg = G.GameConfig(seed, steps=4, distractors=1, spread=1, verbs="plain")
        puzzle = G.Game(cfg).world.puzzles[0]
        assert puzzle.answer not in puzzle.slips and "wrong_rule" in puzzle.slips.values()
        assert {"ignored_modifier", "ignored_conversion", "inverted_ratio"} <= set(puzzle.slips.values())
        for value, name in puzzle.slips.items():
            game, verb = at_the_dial(cfg)
            event = game.step(f"{verb} {value}")
            assert event.slip == name and event.reward == 0
            assert event.kind == ("dial_fatal" if value > G.FATAL_FACTOR * puzzle.answer else "dial_wrong")
            if event.kind == "dial_wrong":
                assert ("LOW" if value < puzzle.answer else "HIGH") in event.observation
            names.add(name)
    assert names == {"wrong_rule", "ignored_modifier", "inverted_modifier", "ignored_conversion", "inverted_ratio", "used_distractor"}


def test_inverted_ratio_is_the_conversion_applied_the_wrong_way() -> None:
    puzzle = G.Game(G.GameConfig(5, steps=4)).world.puzzles[0]
    by_name = {name: value for value, name in puzzle.slips.items()}
    assert by_name["ignored_conversion"] == puzzle.answer * puzzle.divisor
    assert by_name["inverted_ratio"] == puzzle.answer * puzzle.divisor**2


def test_one_reading_fits_both_rules_and_two_tell_them_apart() -> None:
    other = {"exponential": "linear", "linear": "exponential", "direct": "inverse", "inverse": "direct"}
    for seed in range(100):
        puzzle = G.Game(G.GameConfig(seed, steps=2, distractors=0)).world.puzzles[0]
        family, params = puzzle._other_rule_fits()[0]  # the other family, fitted to the reading at input 1
        params = dict(params, start=puzzle.params.get("s"))
        assert family == other[puzzle.family]
        assert G.rule_value(family, params, 1) == puzzle.reading(1)
        assert G.rule_value(family, params, 2) != puzzle.reading(2)


@pytest.mark.parametrize("wrong_first,expected", [(0, 1.0), (1, 0.5), (2, 0.25)])
def test_reward_by_entry(wrong_first: int, expected: float) -> None:
    game, verb = at_the_dial(G.GameConfig(3, steps=3, verbs="plain"))
    answer = game.world.puzzles[0].answer
    for k in range(wrong_first):
        event = game.step(f"{verb} {answer - 1 - k}" if answer > 2 else f"{verb} {answer + 1 + k}")
        assert event.kind == "dial_wrong" and event.attempt == k + 1 and not game.over
    event = game.step(f"{verb} {answer}")
    assert event.kind == "dial_correct" and event.reward == expected and game.won
    m = game.metrics()
    assert m["norm_score"] == expected and m["first_try_correct"] == (wrong_first == 0)
    assert [e["outcome"] for e in m["doors"][0]["entries"]][-1] == "correct"


def test_third_wrong_entry_and_far_too_high_are_fatal() -> None:
    game, verb = at_the_dial(G.GameConfig(3, steps=3, verbs="plain"))
    answer = game.world.puzzles[0].answer
    events = [game.step(f"{verb} {answer + k}") for k in (1, 2, 3)]
    assert [e.kind for e in events] == ["dial_wrong", "dial_wrong", "dial_fatal"]
    assert "HIGH" in events[0].observation and "lamp 1 of 3" in events[0].observation
    assert game.over and not game.won and game.metrics()["norm_score"] == 0 and G.LOST in events[-1].observation
    assert game.step("look").kind == "over"

    game, verb = at_the_dial(G.GameConfig(3, steps=3, verbs="plain"))
    event = game.step(f"{verb} {G.FATAL_FACTOR * answer + 1}")
    assert event.kind == "dial_fatal" and event.attempt == 1 and game.over and game.metrics()["doors"][0]["fatal"]
    assert game.step(f"{verb} {G.FATAL_FACTOR * answer}").kind == "over"


def test_two_doors_share_the_score() -> None:
    cfg = G.GameConfig(4, doors=2, steps=2, verbs="plain")
    commands, _ = solver.solve_game(cfg)
    game, dials = G.Game(cfg), 0
    for c in commands:
        if c.split()[0] == "set" and dials == 0:
            wrong = game.world.puzzles[0].answer + 1
            assert game.step(f"set {wrong}").kind == "dial_wrong"
        dials += c.split()[0] == "set"
        game.step(c)
    assert game.won and game.metrics()["norm_score"] == pytest.approx((0.5 + 1.0) / 2)


def test_lab_verbs_are_refused_until_help_is_read() -> None:
    game = G.Game(G.GameConfig(8, verbs="lab", distractors=3))
    note = next(n for r in game.world.rooms if r.id == game.room for n in r.notes) if game.world.rooms[game.room].notes else None
    for obvious in ("read", "examine", "test", "use", "set", "enter", "open", "take"):
        event = game.step(f"{obvious} {note or 'door'}")
        assert event.kind == "rejected" and f'I don\'t know the verb "{obvious}"' in event.observation
    text = game.step("help").observation
    for verb in game.world.verbs.values():
        assert verb in text and verb not in sum(G.PLAIN_VERBS.values(), ())
    assert game.metrics()["rejected_commands"] == 8 and game.metrics()["help_used"]
    plain = G.Game(G.GameConfig(8, verbs="plain", distractors=3))
    assert plain.step("examine door").kind in ("read", "rejected")
    assert "I don't know the verb" not in plain.step("read door").observation


def test_modifier_note_is_at_least_spread_moves_from_the_door() -> None:
    for spread in (1, 2, 3, 4):
        for seed in range(40):
            world = G.Game(G.GameConfig(seed, doors=2, steps=3, spread=spread)).world
            for i in range(2):
                assert world.distance(world.door_rooms[i], world.far_rooms[i], {0, 1}) >= spread
                notes = [world.notes[n] for n in world.rooms[world.far_rooms[i]].notes]
                assert any(n.role == "modifier" and n.door == i for n in notes)


def test_useful_means_new_information_or_a_step_towards_it() -> None:
    cfg = G.GameConfig(21, steps=3, spread=2, distractors=1, verbs="plain")
    commands, _ = solver.solve_game(cfg)
    game = G.Game(cfg)
    assert game.step("help").useful and not game.step("help").useful
    for c in commands[1:]:
        if c.startswith(("read", "test")):
            first = game.step(c)
            again = game.step(c)
            assert first.useful and not again.useful, c
        elif c.startswith("set"):
            assert not game._pending()  # the solver has seen everything before it touches the dial
            assert not game.step("look").useful
            assert game.step(c).useful
        else:
            game.step(c)
    assert game.won


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("scan red note", "scan red note"),
        ("<think>the note is red</think>\n\nscan red note", "scan red note"),
        ("<think>never closed, so no command: tune 12", ""),
        ("go north\nthen go east", "go north then go east"),
        ("", ""),
    ],
)
def test_clean_command(raw: str, expected: str) -> None:
    assert G.clean_command(raw) == expected


def test_decision_rows() -> None:
    rows = generator.decision_rows(120, seed=5, knobs=generator.KNOBS, rollouts=[], on_policy_share=0.5)
    assert rows == generator.decision_rows(120, seed=5, knobs=generator.KNOBS, rollouts=[], on_policy_share=0.5)
    assert {r["state_kind"] for r in rows} == set(generator.STATE_KINDS)
    other = generator.decision_rows(120, seed=6, knobs=generator.KNOBS, rollouts=[], on_policy_share=0.5)
    assert not {r["game"]["seed"] for r in rows} & {r["game"]["seed"] for r in other}
    for r in rows:
        messages = r["responses_create_params"]["input"]
        assert [m["role"] for m in messages[:2]] == ["system", "user"] and messages[-1]["role"] == "user"
        cfg = G.GameConfig.from_dict(r["game"])
        game = G.Game(cfg)
        prefix = [m["content"] for m in messages if m["role"] == "assistant"]
        replies = [game.step(c).observation for c in prefix]
        assert replies == [m["content"] for m in messages[2:] if m["role"] == "user"] and not game.over
        assert r["agent_ref"]["name"] == "lab_escape_simple_agent"
        tries = game.doors[game.current_door()]["tries"]
        if r["state_kind"] == "first_try":
            assert tries == 0 and not game._pending()
        if r["state_kind"] == "after_slip":
            assert tries in (1, 2) and "The gauge beside it reads" in messages[-1]["content"]
            assert all(e["slip"] != "other" for e in game.doors[game.current_door()]["entries"])
        if r["state_kind"] == "after_rejection":
            assert "I don't know the verb" in messages[-1]["content"] or messages[-2]["content"] == "help"


def test_on_policy_states_come_from_played_episodes() -> None:
    cfg = G.GameConfig(77, steps=3)
    commands, _ = solver.solve_game(cfg)
    played = ["look", "read door", *commands]
    rollout = {"info": {"game": asdict(cfg)}, "response": {"output": [
        {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": f"<think>hm</think>\n{c}"}]} for c in played]}}
    rows = generator.decision_rows(10, seed=1, knobs=generator.KNOBS, rollouts=[rollout], on_policy_share=1.0)
    assert all(r["state_kind"] == "on_policy" and r["game"] == asdict(cfg) for r in rows)
    for r in rows:
        prefix = [m["content"] for m in r["responses_create_params"]["input"] if m["role"] == "assistant"]
        assert prefix == played[: len(prefix)]


def test_episode_rows() -> None:
    row = generator.episode_row(G.GameConfig(1, doors=2))
    assert row["agent_ref"]["name"] == "lab_escape_gymnasium_agent"
    assert row["responses_create_params"]["input"] == [{"role": "system", "content": G.SYSTEM_PROMPT}]
    assert row["max_episode_steps"] >= row["solver_commands"]


def test_state_kind_weights_can_be_set() -> None:
    rows = generator.decision_rows(60, seed=7, knobs=generator.KNOBS, rollouts=[], on_policy_share=0.0,
                                   kinds={"explore": 0.7, "after_rejection": 0.3})
    assert {r["state_kind"] for r in rows} == {"explore", "after_rejection"}
