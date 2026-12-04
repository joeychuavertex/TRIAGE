# SPDX-License-Identifier: Apache-2.0
import asyncio
import random
from collections import Counter
from fractions import Fraction

import pytest

from nemo_gym.verifier_fixture import exercise_verifier_fixture

from ..app import VERIFIER_FIXTURE, extract_letter
from ..generator import GENERATORS, LETTERS, GenerationError, _dou, _formula_str, _parse_formula, generate


def test_verifier_fixture() -> None:
    asyncio.run(
        exercise_verifier_fixture(
            VERIFIER_FIXTURE,
            reward_range=(0.0, 1.0),
            higher_is_better=True,
            determinism="unknown",  # pure function of the saved response; no RNG,
        )
    )


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Answer: C", "C"),
        ("blah\n**Answer:** (d)", "D"),
        ("Final answer: [A]", "A"),
        ("<think>Answer: A</think>\nAnswer: B", "B"),
        ("<think>never closed Answer: A", None),
        ("so \\boxed{C}", "C"),
        ("Answer: A\n...on reflection...\nAnswer: D", "D"),
        ("no letter here", None),
    ],
)
def test_extract_letter(text, expected) -> None:
    assert extract_letter(text) == expected


def test_generation_is_deterministic() -> None:
    a = generate(30, seed=7, generators=list(GENERATORS), min_steps=2, max_steps=5)
    b = generate(30, seed=7, generators=list(GENERATORS), min_steps=2, max_steps=5)
    assert a == b


def test_rows_are_well_formed() -> None:
    rows = generate(600, seed=1, generators=list(GENERATORS), min_steps=2, max_steps=6)
    gold_positions = Counter()
    for r in rows:
        opts = [list(o.values())[0] for o in r["options"]]
        assert len(opts) == 4 and len(set(opts)) == 4, "options must be distinct"
        em = r["metadata"]["error_models"]
        assert sorted(em) == list(LETTERS)
        assert em[r["expected_answer"]] == "correct"
        assert sum(v == "correct" for v in em.values()) == 1
        assert "Answer: A/B/C/D" in r["responses_create_params"]["input"][0]["content"]
        assert r["agent_ref"]["name"] == "chain_and_choose_simple_agent"
        gold_positions[r["expected_answer"]] += 1
    # gold letter roughly uniform, so there is no positional shortcut to learn
    assert min(gold_positions.values()) > 600 / 4 * 0.75


def test_formula_helpers() -> None:
    c = _parse_formula("C6H5Br2NO2")
    assert c == {"C": 6, "H": 5, "Br": 2, "N": 1, "O": 2}
    assert _formula_str(c) == "C6H5Br2NO2"
    assert _dou(_parse_formula("C6H6")) == 4
    assert _dou(_parse_formula("C2H4Br2")) == 0


def test_scaling_answer_matches_independent_recomputation() -> None:
    rng = random.Random(3)
    checked = 0
    for _ in range(600):
        try:
            t = GENERATORS["scaling"](rng, 3)
        except GenerationError:
            continue  # degenerate sample; make_row() resamples these
        checked += 1
        expected = 1.0
        for e, f in zip(t.extra["exponents"], t.extra["factors"]):
            expected *= float(Fraction(f)) ** float(Fraction(e))
        assert abs(float(Fraction(t.correct)) - expected) < 1e-9 * max(1.0, expected)
        assert t.distractors["inverted_ratio"] != t.correct or expected == 1.0
    assert checked > 200


def test_units_answer_matches_independent_recomputation() -> None:
    from ..generator import _PREFIX, _SI_PREFIX

    rng = random.Random(5)
    for _ in range(300):
        t = GENERATORS["units"](rng, 3)
        m, e0 = t.extra["mantissa"], t.extra["e0"]
        value = m * 10.0**e0
        for p, b, k in t.extra["factors"]:
            value *= (10.0 ** (_PREFIX[p] - _PREFIX[_SI_PREFIX[b]])) ** k
        mant, exp = t.correct.split(" × 10^")
        assert abs(float(mant) * 10.0 ** int(exp) - value) <= 0.006 * value
