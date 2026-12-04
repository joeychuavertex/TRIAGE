# SPDX-License-Identifier: Apache-2.0
"""Procedural task generator for the Chain-and-Choose game.

Every task is a 4-option multiple-choice question whose correct answer needs a
chain of N dependent steps. The three wrong options are not random: each one is
what you get if you make one specific, named mistake in the chain (skip a step,
drop an exponent, invert a prefix, ...). That is exactly how GPQA distractors
are built, so the game trains the habit GPQA punishes the lack of: carry every
step through and check the result against the options instead of picking the
one that "looks right".

Generators
----------
- ``scaling``       proportionality / scaling laws (physics-style)
- ``units``         compound-unit conversion with SI prefixes and powers
- ``formula_chain`` molecular-formula bookkeeping through ordered reactions,
                    optionally asking for the degree of unsaturation (chemistry)

All randomness flows from a single ``random.Random(seed)`` so datasets are
reproducible.
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Callable, Optional

LETTERS = ["A", "B", "C", "D"]

PROMPT_HEADER = (
    "Answer the following multiple choice question. The last line of your response should be in the "
    "following format: 'Answer: A/B/C/D' (e.g. 'Answer: A')."
)


@dataclass
class Task:
    generator: str
    question: str
    correct: str
    distractors: dict[str, str]  # error_model -> option text
    n_steps: int
    extra: dict = field(default_factory=dict)


class GenerationError(Exception):
    """Raised when a sampled instance is degenerate; the caller resamples."""


# --------------------------------------------------------------------------------------
# Generator 1: scaling laws
# --------------------------------------------------------------------------------------

_SCALING_VARS = [
    ("r", "the radius"),
    ("q", "the charge"),
    ("T", "the absolute temperature"),
    ("m", "the mass"),
    ("d", "the separation"),
    ("f", "the frequency"),
    ("v", "the speed"),
    ("L", "the length"),
    ("n", "the number density"),
]
_SCALING_QUANTITIES = [
    "the scattering rate",
    "the radiated power",
    "the force",
    "the energy density",
    "the diffusion time",
    "the tunnelling probability prefactor",
    "the signal amplitude",
]
_EXPONENTS = [-3, -2, -1, 1, 2, 3, Fraction(1, 2), Fraction(-1, 2)]
_FACTORS = [Fraction(2), Fraction(3), Fraction(1, 2), Fraction(1, 3), Fraction(4), Fraction(1, 4), Fraction(9)]
_FACTOR_WORDS = {
    Fraction(2): "doubled",
    Fraction(3): "tripled",
    Fraction(4): "quadrupled",
    Fraction(9): "increased ninefold",
    Fraction(1, 2): "halved",
    Fraction(1, 3): "reduced to one third",
    Fraction(1, 4): "reduced to one quarter",
}


def _pow_exact(base: Fraction, exp) -> Fraction:
    exp = Fraction(exp)
    if exp.denominator == 1:
        return base ** int(exp)
    if exp.denominator != 2:
        raise GenerationError("only half-integer exponents supported")
    # need a perfect square numerator and denominator
    num_root = int(round(base.numerator**0.5))
    den_root = int(round(base.denominator**0.5))
    if num_root * num_root != base.numerator or den_root * den_root != base.denominator:
        raise GenerationError("non-square base for half exponent")
    root = Fraction(num_root, den_root)
    return root ** int(exp * 2)


def _fmt_exp(e) -> str:
    e = Fraction(e)
    return str(e.numerator) if e.denominator == 1 else f"({e.numerator}/{e.denominator})"


def _fmt_frac(x: Fraction) -> str:
    return str(x.numerator) if x.denominator == 1 else f"{x.numerator}/{x.denominator}"


def gen_scaling(rng: random.Random, n_steps: int) -> Task:
    n_vars = max(2, min(n_steps, 4))
    chosen = rng.sample(_SCALING_VARS, n_vars)
    exps = [rng.choice(_EXPONENTS) for _ in chosen]
    facs = [rng.choice(_FACTORS) for _ in chosen]

    def total(exps_, facs_, skip: Optional[int] = None) -> Fraction:
        out = Fraction(1)
        for i, (e, f) in enumerate(zip(exps_, facs_)):
            if i == skip:
                continue
            out *= _pow_exact(f, e)
        return out

    answer = total(exps, facs)

    # law string, e.g. "Q ∝ r^2 · T^(1/2) / d^3"
    num = [f"{s}^{_fmt_exp(e)}" if e != 1 else s for (s, _), e in zip(chosen, exps) if e > 0]
    den = [f"{s}^{_fmt_exp(-e)}" if e != -1 else s for (s, _), e in zip(chosen, exps) if e < 0]
    law = " · ".join(num) if num else "1"
    if den:
        law += " / (" + " · ".join(den) + ")" if len(den) > 1 else " / " + den[0]
    quantity = rng.choice(_SCALING_QUANTITIES)
    changes = ", ".join(f"{name} ({sym}) is {_FACTOR_WORDS[f]}" for (sym, name), f in zip(chosen, facs))
    question = (
        f"In a model system, {quantity} Q obeys Q ∝ {law}, with everything else held fixed. "
        f"In a new configuration {changes}. By what factor does Q change (new Q divided by old Q)?"
    )

    distractors: dict[str, str] = {}
    # 1) dropped exponent: treat one non-unit exponent as ±1
    idx = [i for i, e in enumerate(exps) if abs(Fraction(e)) != 1]
    if idx:
        i = rng.choice(idx)
        e2 = list(exps)
        e2[i] = 1 if exps[i] > 0 else -1
        distractors["dropped_exponent"] = _fmt_frac(total(e2, facs))
    # 2) sign flip: forget a variable sits in the denominator (or numerator)
    i = rng.randrange(n_vars)
    e2 = list(exps)
    e2[i] = -exps[i]
    distractors["flipped_sign"] = _fmt_frac(total(e2, facs))
    # 3) ignored one of the changes (skipped a step)
    distractors["skipped_step"] = _fmt_frac(total(exps, facs, skip=rng.randrange(n_vars)))
    # 4) reported the inverse ratio (old/new)
    distractors["inverted_ratio"] = _fmt_frac(1 / answer)

    extra = {"law": law, "exponents": [_fmt_exp(e).strip("()") for e in exps], "factors": [_fmt_frac(f) for f in facs]}
    return Task("scaling", question, _fmt_frac(answer), distractors, n_vars, extra)


# --------------------------------------------------------------------------------------
# Generator 2: compound unit conversion
# --------------------------------------------------------------------------------------

_PREFIX = {"G": 9, "M": 6, "k": 3, "": 0, "c": -2, "m": -3, "µ": -6, "n": -9}
_BASES = ["m", "g", "s", "J", "N", "mol", "A", "Pa"]
# SI target prefix for each base (g -> kg is the classic trap)
_SI_PREFIX = {"m": "", "g": "k", "s": "", "J": "", "N": "", "mol": "", "A": "", "Pa": ""}
_POWERS = [-3, -2, -1, 1, 2, 3]


def _unit_str(factors: list[tuple[str, str, int]]) -> str:
    parts = []
    for p, b, k in factors:
        parts.append(f"{p}{b}" + ("" if k == 1 else f"^{k}"))
    return "·".join(parts)


def _sci(value_exp10: int, mantissa: float) -> str:
    # normalise mantissa into [1, 10)
    while mantissa >= 10:
        mantissa /= 10
        value_exp10 += 1
    while mantissa < 1:
        mantissa *= 10
        value_exp10 -= 1
    return f"{mantissa:.2f} × 10^{value_exp10}"


def gen_units(rng: random.Random, n_steps: int) -> Task:
    n_factors = max(2, min(n_steps, 4))
    bases = rng.sample(_BASES, n_factors)
    factors = []
    for b in bases:
        src_prefix = rng.choice([p for p in _PREFIX if p != _SI_PREFIX[b]])
        factors.append((src_prefix, b, rng.choice(_POWERS)))
    # make sure at least one power has |k| > 1 so the classic trap exists
    if all(abs(k) == 1 for _, _, k in factors):
        p, b, k = factors[0]
        factors[0] = (p, b, 2 if k > 0 else -2)
    target = [(_SI_PREFIX[b], b, k) for _, b, k in factors]

    mantissa = round(rng.uniform(1.0, 9.9), 1)
    e0 = rng.randint(-4, 4)

    def shift(skip: Optional[int] = None, no_power: Optional[int] = None, invert: Optional[int] = None) -> int:
        s = 0
        for i, (p, b, k) in enumerate(factors):
            if i == skip:
                continue
            d = _PREFIX[p] - _PREFIX[_SI_PREFIX[b]]
            kk = (1 if k > 0 else -1) if i == no_power else k
            term = d * kk
            if i == invert:
                term = -term
            s += term
        return s

    correct = _sci(e0 + shift(), mantissa)
    question = (
        f"A measured quantity has the value {mantissa:.1f} × 10^{e0} {_unit_str(factors)}. "
        f"Express it in SI units, {_unit_str(target)}."
    )
    distractors: dict[str, str] = {}
    pw = [i for i, (_, _, k) in enumerate(factors) if abs(k) > 1]
    distractors["dropped_exponent"] = _sci(e0 + shift(no_power=rng.choice(pw)), mantissa)
    nonzero = [i for i, (p, b, _) in enumerate(factors) if _PREFIX[p] != _PREFIX[_SI_PREFIX[b]]]
    distractors["inverted_prefix"] = _sci(e0 + shift(invert=rng.choice(nonzero)), mantissa)
    distractors["skipped_step"] = _sci(e0 + shift(skip=rng.choice(nonzero)), mantissa)
    distractors["off_by_ten"] = _sci(e0 + shift() + rng.choice([-1, 1]), mantissa)
    extra = {"source_unit": _unit_str(factors), "factors": factors, "mantissa": mantissa, "e0": e0}
    return Task("units", question, correct, distractors, n_factors, extra)


# --------------------------------------------------------------------------------------
# Generator 3: molecular-formula bookkeeping through a reaction sequence
# --------------------------------------------------------------------------------------

_STARTS = {
    "C7H8O": "benzyl alcohol",
    "C6H12O": "cyclohexanol",
    "C5H10": "2-methyl-2-butene",
    "C8H10": "ethylbenzene",
    "C4H8O2": "butanoic acid",
    "C6H10": "cyclohexene",
    "C10H16O": "a monoterpene ketone",
    "C9H10O2": "an aromatic ester precursor",
}
# (description, delta)
_OPS: list[tuple[str, dict[str, int]]] = [
    ("hydration of a C=C bond (add H2O)", {"H": 2, "O": 1}),
    ("acid-catalysed dehydration (lose H2O)", {"H": -2, "O": -1}),
    ("catalytic hydrogenation of one C=C bond (add H2)", {"H": 2}),
    ("oxidation of a secondary alcohol to a ketone (lose H2)", {"H": -2}),
    ("decarboxylation (lose CO2)", {"C": -1, "O": -2}),
    ("addition of Br2 across a C=C bond", {"Br": 2}),
    ("conversion of one OH group to Cl with SOCl2 (−OH, +Cl)", {"O": -1, "H": -1, "Cl": 1}),
    ("Fischer esterification of a carboxylic acid with methanol (net +CH2)", {"C": 1, "H": 2}),
    ("addition of CH3MgBr to a ketone followed by aqueous workup (net +CH4)", {"C": 1, "H": 4}),
    ("aromatic nitration (−H, +NO2)", {"H": -1, "N": 1, "O": 2}),
]
_HILL_REST = ["Br", "Cl", "N", "O"]


def _parse_formula(f: str) -> dict[str, int]:
    import re

    out: dict[str, int] = {}
    for el, n in re.findall(r"([A-Z][a-z]?)(\d*)", f):
        out[el] = out.get(el, 0) + (int(n) if n else 1)
    return out


def _formula_str(c: dict[str, int]) -> str:
    def part(el):
        n = c.get(el, 0)
        return "" if n == 0 else (el if n == 1 else f"{el}{n}")

    return part("C") + part("H") + "".join(part(e) for e in _HILL_REST)


def _dou(c: dict[str, int]) -> Fraction:
    halogens = c.get("Cl", 0) + c.get("Br", 0)
    return Fraction(2 * c.get("C", 0) + 2 + c.get("N", 0) - c.get("H", 0) - halogens, 2)


def gen_formula_chain(rng: random.Random, n_steps: int) -> Task:
    n_ops = max(2, min(n_steps, 6))
    start = rng.choice(list(_STARTS))
    ops = [rng.choice(_OPS) for _ in range(n_ops)]

    def apply(seq: list[dict[str, int]]) -> dict[str, int]:
        c = dict(_parse_formula(start))
        for d in seq:
            for el, v in d.items():
                c[el] = c.get(el, 0) + v
                if c[el] < 0:
                    raise GenerationError("negative atom count")
        return c

    deltas = [d for _, d in ops]
    final = apply(deltas)
    if _dou(final) < 0 or _dou(final).denominator != 1:
        raise GenerationError("unphysical product")
    ask_dou = rng.random() < 0.35

    def render(c: dict[str, int]) -> str:
        return str(_dou(c)) if ask_dou else _formula_str(c)

    steps_txt = "; ".join(f"({i + 1}) {desc}" for i, (desc, _) in enumerate(ops))
    target = "degree of unsaturation (rings + π bonds)" if ask_dou else "molecular formula"
    question = (
        f"A compound with molecular formula {start} is taken through the following sequence, in order: "
        f"{steps_txt}. Assume each step proceeds exactly once as described. What is the {target} "
        f"of the final product?"
    )

    distractors: dict[str, str] = {}
    i = rng.randrange(n_ops)
    try:
        distractors["skipped_step"] = render(apply(deltas[:i] + deltas[i + 1 :]))
    except GenerationError:
        pass
    i = rng.randrange(n_ops)
    try:
        distractors["repeated_step"] = render(apply(deltas[: i + 1] + [deltas[i]] + deltas[i + 1 :]))
    except GenerationError:
        pass
    i = rng.randrange(n_ops)
    try:
        rev = {k: -v for k, v in deltas[i].items()}
        distractors["reversed_step"] = render(apply(deltas[:i] + [rev] + deltas[i + 1 :]))
    except GenerationError:
        pass
    if ask_dou:
        # classic DoU slip: forget that halogens count like H
        c = dict(final)
        halo = c.pop("Cl", 0) + c.pop("Br", 0)
        if halo:
            distractors["dou_ignored_halogen"] = str(_dou(c))
        distractors["off_by_one"] = str(_dou(final) + rng.choice([-1, 1]))
    else:
        c = dict(final)
        c["H"] = c.get("H", 0) + rng.choice([-2, 2])
        if c["H"] >= 0:
            distractors["hydrogen_count_slip"] = _formula_str(c)
    return Task("formula_chain", question, render(final), distractors, n_ops, {"start": start, "ask_dou": ask_dou})


GENERATORS: dict[str, Callable[[random.Random, int], Task]] = {
    "scaling": gen_scaling,
    "units": gen_units,
    "formula_chain": gen_formula_chain,
}


# --------------------------------------------------------------------------------------
# Assembling a Gym row
# --------------------------------------------------------------------------------------


def build_options(task: Task, rng: random.Random) -> tuple[list[tuple[str, str]], str, dict[str, str]]:
    """Pick 3 distinct distractors, shuffle with the correct answer, return (options, gold_letter, letter->error)."""
    pool = [(k, v) for k, v in task.distractors.items() if v != task.correct]
    rng.shuffle(pool)
    chosen: list[tuple[str, str]] = []
    seen = {task.correct}
    for k, v in pool:
        if v not in seen:
            chosen.append((k, v))
            seen.add(v)
        if len(chosen) == 3:
            break
    if len(chosen) < 3:
        raise GenerationError("not enough distinct distractors")
    entries = [("correct", task.correct)] + chosen
    rng.shuffle(entries)  # uniform gold position -> no letter prior to exploit
    options = [(LETTERS[i], text) for i, (_, text) in enumerate(entries)]
    gold = LETTERS[[k for k, _ in entries].index("correct")]
    error_models = {LETTERS[i]: k for i, (k, _) in enumerate(entries)}
    return options, gold, error_models


def make_row(generator: str, n_steps: int, rng: random.Random, agent_name: str) -> dict:
    for _ in range(200):
        try:
            task = GENERATORS[generator](rng, n_steps)
            options, gold, error_models = build_options(task, rng)
            break
        except GenerationError:
            continue
    else:  # pragma: no cover
        raise RuntimeError(f"could not generate a valid {generator} task")

    options_text = "\n".join(f"{l}: {t}" for l, t in options)
    problem = f"{task.question}\n{options_text}"
    content = f"{PROMPT_HEADER}\n\n{problem}"
    task_id = hashlib.sha1(problem.encode()).hexdigest()[:16]
    return {
        "responses_create_params": {"input": [{"role": "user", "content": content}]},
        "question": task.question,
        "options": [{l: t} for l, t in options],
        "expected_answer": gold,
        "task_id": f"cac-{generator}-{task_id}",
        "metadata": {
            "generator": generator,
            "n_steps": task.n_steps,
            "error_models": error_models,
            **task.extra,
        },
        "agent_ref": {"type": "responses_api_agents", "name": agent_name},
    }


def generate(
    size: int,
    seed: int,
    generators: list[str],
    min_steps: int,
    max_steps: int,
    agent_name: str = "chain_and_choose_simple_agent",
) -> list[dict]:
    rng = random.Random(seed)
    rows = []
    for i in range(size):
        g = generators[i % len(generators)]
        rows.append(make_row(g, rng.randint(min_steps, max_steps), rng, agent_name))
    return rows


def main() -> None:
    import argparse
    from pathlib import Path

    ap = argparse.ArgumentParser(description="Generate Chain-and-Choose tasks as NeMo Gym JSONL.")
    ap.add_argument("--size", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--generators", default="scaling,units,formula_chain")
    ap.add_argument("--min-steps", type=int, default=2)
    ap.add_argument("--max-steps", type=int, default=5)
    ap.add_argument("--agent-name", default="chain_and_choose_simple_agent")
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    rows = generate(a.size, a.seed, a.generators.split(","), a.min_steps, a.max_steps, a.agent_name)
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    with open(a.output, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} rows -> {a.output}")


if __name__ == "__main__":
    main()
