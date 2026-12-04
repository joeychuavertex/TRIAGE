# SPDX-License-Identifier: Apache-2.0
"""Lab Escape: a text adventure in which every locked door needs a calculation.

Pure Python, no dependencies, deterministic for a given ``GameConfig``.

One door = one puzzle:

* a **machine** whose rule has to be found by testing it. One test shows one input and its output,
  for example "2 cells at the start, 6 cells after 1 h". One reading fits two rules (x3 per hour, or
  +4 per hour), so a second test is needed to tell them apart;
* **givens** written on notes in different rooms (the starting amount, the working input);
* from 3 steps up, a **modifier** note placed as far from the door as the map allows ("the incubator
  runs at half speed");
* from 4 steps up, a **conversion** note (the dial counts flasks, not cells);
* **distractor** notes about other bays.

The dial takes one number. Every known slip (wrong rule, ignored modifier, inverted ratio, ...) is
computed when the puzzle is built, and a puzzle is only kept if all those values differ from each
other and from the answer. A wrong entry can therefore be labelled with the slip that produced it.

Difficulty knobs (``GameConfig``): doors, steps, rule, spread, distractors, verbs.
"""

from __future__ import annotations

import random
import re
from collections import deque
from dataclasses import asdict, dataclass, field
from fractions import Fraction
from typing import Optional

# TALES' zero-shot prompt, as shipped in NeMo Gym's resources_servers/tales/data/example.jsonl, so the
# game is played under the same instructions as the benchmark it is meant to help with.
SYSTEM_PROMPT = (
    "You are playing a text-based game and your goal is to finish it with the highest score. "
    "Upon reading the text observation, provide a *single* short phrase to interact with the game, "
    "e.g. `get lamp` (without the backticks). When stuck, try using the `help` command to see what "
    "commands are available."
)

TRY_REWARDS = (1.0, 0.5, 0.25)  # door solved on the first, second, third entry
MAX_TRIES = len(TRY_REWARDS)
FATAL_FACTOR = 4  # an entry above FATAL_FACTOR x the answer wrecks the machine
MAX_DIAL = 9999

DIRS = {"north": (0, 1), "south": (0, -1), "east": (1, 0), "west": (-1, 0)}
OPPOSITE = {"north": "south", "south": "north", "east": "west", "west": "east"}
DIR_ALIASES = {"n": "north", "s": "south", "e": "east", "w": "west", **{d: d for d in DIRS}}

PLAIN_VERBS = {"read": ("read", "examine", "inspect"), "test": ("test", "run", "use"), "dial": ("set", "enter", "dial", "turn")}
LAB_VERBS = {"read": ("scan", "survey", "decode"), "test": ("assay", "prime", "cycle"), "dial": ("tune", "index", "latch")}

TEST_INPUTS = {"growth": (1, 2, 3), "ratio": (1, 2, 3, 4)}
FAMILIES = {"growth": ("exponential", "linear"), "ratio": ("direct", "inverse")}
INVERSE_MODIFIER = {"half": "double", "double": "half", "minus": "plus", "plus": "minus"}

ROOMS = [
    ("Cold Room", "Steel shelves hum behind a film of frost."),
    ("Wet Lab", "Benches crowded with glassware run the length of the room."),
    ("Corridor", "A strip light flickers over a long grey corridor."),
    ("Office", "A desk, a dead monitor and a chair with three wheels."),
    ("Clean Room", "White walls, white floor, a smell of alcohol."),
    ("Greenhouse", "Rows of seedlings sit under violet lamps."),
    ("Server Closet", "Racks of blinking boxes fill a narrow closet."),
    ("Loading Bay", "Crates are stacked beside a rolled-down shutter."),
    ("Store Room", "Cardboard boxes are piled to the ceiling."),
    ("Pipe Gallery", "Pipes as thick as an arm cross the ceiling."),
    ("Wash Room", "A row of deep sinks and an eye-wash station."),
    ("Archive", "Grey filing cabinets stand in dusty rows."),
    ("Break Room", "A kettle, a fridge and a table with a ring of coffee stains."),
    ("Workshop", "Tools hang on a pegboard above a scarred bench."),
    ("Dark Room", "A red bulb is the only light."),
    ("Autoclave Room", "Two steel drums tick as they cool."),
    ("Freezer Hall", "Chest freezers line both walls."),
    ("Gas Store", "Tall cylinders are chained to the wall."),
    ("Microscope Room", "Hooded instruments sit on vibration tables."),
    ("Stairwell", "Concrete stairs lead nowhere: the upper door is welded shut."),
    ("Lobby", "A reception desk faces a wall of dead screens."),
    ("Boiler Room", "A furnace mutters behind a wire cage."),
    ("Tank Room", "Glass tanks bubble under a low ceiling."),
    ("Supply Closet", "Shelves of gloves, tubes and tape."),
    ("Observation Deck", "A window looks down on an empty test floor."),
    ("Chemical Store", "Brown bottles sit behind sliding glass."),
    ("Lecture Room", "Rows of folding seats face a blank whiteboard."),
    ("Kennel", "Empty cages, each with a paper tag."),
]
NOTE_NAMES = [f"{c} {n}" for n in ("note", "memo", "card") for c in
              ("red", "blue", "green", "yellow", "white", "pink", "orange", "grey", "purple", "brown")]
NOISE_NOTES = [
    "Fire drill on the 14th at 9 sharp.",
    "Cold room target: 4 degrees. Do not prop the door.",
    "Whoever took 12 pipette boxes from the store room: bring them back.",
    "Night shift starts at 22. Sign the sheet.",
    "Canteen closed on the 3rd. Bring lunch.",
    "Locker 31 has a new code. Ask at the desk.",
]

_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_OPEN_THINK = re.compile(r"<think>.*\Z", re.DOTALL | re.IGNORECASE)


def clean_command(raw: str) -> str:
    """The model's reply -> the one command the game receives. Reasoning is dropped; an unclosed
    <think> block means the model ran out of budget while thinking, so the command is empty. Line
    breaks become spaces, so one reply is always one command."""
    text = _OPEN_THINK.sub("", _THINK_BLOCK.sub("", raw or ""))
    return " ".join(text.split())[:200]


class GenerationError(Exception):
    pass


@dataclass(frozen=True)
class GameConfig:
    seed: int = 0
    doors: int = 1  # locked doors in a row (1-3)
    steps: int = 3  # 2: rule + given, 3: + far modifier, 4: + unit conversion
    rule: str = "mixed"  # growth (linear or exponential), ratio (direct or inverse), mixed
    spread: int = 2  # moves between the door and the modifier note; also how scattered the givens are (1-4)
    distractors: int = 2  # notes about other bays, per door (0-3)
    verbs: str = "lab"  # lab: game-specific verbs, found with `help`; plain: read / test / set

    def __post_init__(self):
        ok = (1 <= self.doors <= 3 and self.steps in (2, 3, 4) and self.rule in ("growth", "ratio", "mixed")
              and 1 <= self.spread <= 4 and 0 <= self.distractors <= 3 and self.verbs in ("lab", "plain"))
        if not ok:
            raise ValueError(f"bad game config: {self}")

    @classmethod
    def from_dict(cls, d: dict) -> "GameConfig":
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d and d[k] is not None})


# ---------------------------------------------------------------------------------------------------
# puzzles
# ---------------------------------------------------------------------------------------------------
def rule_value(family: str, p: dict, x) -> Optional[Fraction]:
    """Output of a rule at input x. None when the rule has no clean value there."""
    x = Fraction(x)
    if family == "exponential":  # start * r^x
        if x.denominator != 1 or x < 0:
            return None
        return Fraction(p["start"]) * Fraction(p["r"]) ** int(x)
    if family == "linear":  # start + k * x
        return Fraction(p["start"]) + Fraction(p["k"]) * x
    if family == "direct":  # c * x
        return Fraction(p["c"]) * x
    if family == "inverse":  # K / x
        return Fraction(p["K"]) / x if x > 0 else None
    raise ValueError(family)


def apply_modifier(modifier: Optional[tuple], u) -> Fraction:
    u = Fraction(u)
    if modifier is None:
        return u
    name, d = modifier
    return {"half": u / 2, "double": u * 2, "minus": u - d, "plus": u + d}[name]


@dataclass
class Puzzle:
    kind: str  # growth | ratio
    family: str  # the true rule
    label: str  # "Bay 3", "Line 2"
    steps: int
    params: dict  # true rule parameters; growth also has s, the size of the machine's test sample
    u: int  # the given input: hours on the schedule, or the working valve setting
    modifier: Optional[tuple] = None  # (name, amount), on the far note
    divisor: Optional[int] = None  # dial unit, on the conversion note
    distractor_label: Optional[str] = None
    distractor_u: Optional[int] = None
    answer: int = 0
    slips: dict = field(default_factory=dict)  # wrong dial value -> name of the slip that gives it

    # what the machine shows for one test
    def reading(self, n: int) -> int:
        p = dict(self.params, start=self.params.get("s"))
        return int(rule_value(self.family, p, n))

    def _value(self, family: str, params: dict, u, modifier, conversion: Optional[str]) -> Optional[int]:
        y = rule_value(family, params, apply_modifier(modifier, u))
        if y is None:
            return None
        if conversion == "div":
            y = y / self.divisor
        elif conversion == "mul":
            y = y * self.divisor
        return int(y) if y.denominator == 1 and y > 0 else None

    def _other_rule_fits(self) -> list[tuple[str, dict]]:
        """The other rule family, fitted to one reading. One fit per test input the player might
        have used: this is what a player gets who tests once and assumes."""
        fits = []
        for n in TEST_INPUTS[self.kind]:
            y = Fraction(self.reading(n))
            if self.family == "exponential":
                s = self.params["s"]
                fits.append(("linear", {"start": self.params["start"], "k": (y - s) / n}))
            elif self.family == "linear":
                ratio = y / self.params["s"]
                root = round(float(ratio) ** (1 / n))
                if Fraction(root) ** n == ratio and root > 1:
                    fits.append(("exponential", {"start": self.params["start"], "r": root}))
            elif self.family == "direct":
                fits.append(("inverse", {"K": y * n}))
            else:
                fits.append(("direct", {"c": y / n}))
        return fits

    def solve(self) -> None:
        """Compute the answer and the value of every slip. Raises GenerationError unless the answer
        is a usable dial number and every slip gives a different number."""
        conv = "div" if self.divisor else None
        answer = self._value(self.family, self.params, self.u, self.modifier, conv)
        if answer is None or answer > MAX_DIAL:
            raise GenerationError("answer is not a dial number")
        candidates: list[tuple[str, Optional[int]]] = []
        for family, params in self._other_rule_fits():
            candidates.append(("wrong_rule", self._value(family, params, self.u, self.modifier, conv)))
        if self.modifier:
            candidates.append(("ignored_modifier", self._value(self.family, self.params, self.u, None, conv)))
            inverted = (INVERSE_MODIFIER[self.modifier[0]], self.modifier[1])
            candidates.append(("inverted_modifier", self._value(self.family, self.params, self.u, inverted, conv)))
        if self.divisor:
            candidates.append(("ignored_conversion", self._value(self.family, self.params, self.u, self.modifier, None)))
            candidates.append(("inverted_ratio", self._value(self.family, self.params, self.u, self.modifier, "mul")))
        if self.distractor_u is not None:
            candidates.append(("used_distractor", self._value(self.family, self.params, self.distractor_u, self.modifier, conv)))
        slips: dict[int, str] = {}
        for name, value in candidates:
            if value is None:
                if name in ("ignored_modifier", "ignored_conversion", "inverted_ratio"):
                    raise GenerationError(f"{name} has no clean value")
                continue
            if value == answer or slips.get(value, name) != name:
                raise GenerationError("two slips give the same number")
            slips[value] = name
        if "wrong_rule" not in slips.values():
            raise GenerationError("the wrong rule has no clean value")
        self.answer, self.slips = answer, slips


def make_puzzle(rng: random.Random, cfg: GameConfig, label: str, distractor_label: Optional[str]) -> Puzzle:
    for _ in range(2000):
        kind = rng.choice(("growth", "ratio")) if cfg.rule == "mixed" else cfg.rule
        family = rng.choice(FAMILIES[kind])
        if kind == "growth":
            s, r = rng.choice((1, 2, 3)), rng.choice((2, 3))
            start = rng.choice([a for a in range(2, 10) if a != s])
            params = {"s": s, "start": start, "r": r} if family == "exponential" else {"s": s, "start": start, "k": s * (r - 1)}
            u = rng.randint(2, 6 if family == "exponential" else 12)
        elif family == "direct":
            params, u = {"c": rng.randint(2, 9)}, rng.randint(2, 12)
        else:
            params, u = {"K": 60 * rng.randint(1, 8)}, rng.choice((2, 3, 4, 5, 6, 8, 10, 12))
        modifier = None
        if cfg.steps >= 3:
            name = rng.choice(("half", "double", "minus", "plus"))
            modifier = (name, 2 if name in ("half", "double") else rng.randint(1, 2))
            if (name == "half" and u % 2) or (name == "minus" and u - modifier[1] < 1):
                continue
        puzzle = Puzzle(kind, family, label, cfg.steps, params, u, modifier)
        if cfg.steps >= 4:
            raw = puzzle._value(family, params, u, modifier, None)
            divisors = [d for d in (2, 3, 4, 5) if raw and raw % d == 0 and raw // d > 1]
            if not divisors:
                continue
            puzzle.divisor = rng.choice(divisors)
        if cfg.distractors >= 1 and distractor_label:
            puzzle.distractor_label = distractor_label
            puzzle.distractor_u = rng.choice([x for x in range(2, 13) if x != u])
        try:
            puzzle.solve()
        except GenerationError:
            continue
        return puzzle
    raise GenerationError("no puzzle with distinct slips found")


# ---------------------------------------------------------------------------------------------------
# texts
# ---------------------------------------------------------------------------------------------------
def _plural(n: int, word: str) -> str:
    return f"{n} {word}" + ("" if n == 1 else "s")


def modifier_text(kind: str, label: str, modifier: tuple) -> str:
    name, d = modifier
    if kind == "growth":
        body = {
            "half": "the incubator runs at half speed. Two hours on the schedule give one hour of growth.",
            "double": "the incubator runs at double speed. One hour on the schedule gives two hours of growth.",
            "minus": f"the incubator needs {_plural(d, 'hour')} to warm up. The schedule includes the warm-up, and nothing grows during it.",
            "plus": f"the culture is loaded {_plural(d, 'hour')} before the schedule starts, and it grows during that time too.",
        }[name]
    else:
        body = {
            "half": "the valve opens half as far as the worksheet says. A setting of 2 on the worksheet is 1 on the valve.",
            "double": "the valve opens twice as far as the worksheet says. A setting of 1 on the worksheet is 2 on the valve.",
            "minus": f"the first {_plural(d, 'step')} of the valve do nothing. Take {d} off the worksheet setting.",
            "plus": f"the valve sits {_plural(d, 'step')} further open than the worksheet says. Add {d} to the worksheet setting.",
        }[name]
    return f"Maintenance notice for {label}: {body}"


def puzzle_texts(p: Puzzle) -> dict:
    """Every text of one puzzle, by role."""
    if p.kind == "growth":
        t = {
            "plaque": f'The plaque on the door reads: "{p.label}. Set the dial to the size of the {p.label} culture when its incubation ends."',
            "start": f"{p.label} log: the culture was seeded with {p.params['start']} cells.",
            "input": f"{p.label} schedule: incubation runs for {p.u} hours.",
            "device": f"The {p.label} incubator. A label says it can run a test culture for 1, 2 or 3 hours.",
        }
        if p.divisor:
            t["conversion"] = f"{p.label} dial: it counts flasks, not cells. One flask holds {p.divisor} cells."
        if p.distractor_u is not None:
            t["distractor"] = f"{p.distractor_label} schedule: incubation runs for {p.distractor_u} hours."
    else:
        t = {
            "plaque": f'The plaque on the door reads: "{p.label}. Set the dial to the pressure the {p.label} gauge shows at its working valve setting."',
            "input": f"{p.label} worksheet: the working valve setting is {p.u}.",
            "device": f"The {p.label} pump. A label says it can be run at valve settings 1 to 4.",
        }
        if p.divisor:
            t["conversion"] = f"{p.label} dial: it counts marks, not kPa. One mark is {p.divisor} kPa."
        if p.distractor_u is not None:
            t["distractor"] = f"{p.distractor_label} worksheet: the working valve setting is {p.distractor_u}."
    if p.modifier:
        t["modifier"] = modifier_text(p.kind, p.label, p.modifier)
    return t


def reading_text(p: Puzzle, n: int) -> str:
    if p.kind == "growth":
        return f"The {p.label} incubator runs a test culture: {p.params['s']} cells at the start, {p.reading(n)} cells after {n} h."
    return f"The {p.label} pump runs at valve setting {n}: the gauge shows {p.reading(n)} kPa."


# ---------------------------------------------------------------------------------------------------
# world
# ---------------------------------------------------------------------------------------------------
@dataclass
class Room:
    id: int
    name: str
    desc: str
    pos: tuple
    segment: int
    exits: dict = field(default_factory=dict)  # direction -> room id
    notes: list = field(default_factory=list)  # note names
    device: Optional[int] = None  # index of the door whose machine stands here
    door: Optional[tuple] = None  # (direction, door index) of the locked door in this room


@dataclass
class Note:
    name: str
    text: str
    door: int
    role: str  # start | input | modifier | conversion | distractor | noise


class World:
    def __init__(self, cfg: GameConfig):
        last = None
        for attempt in range(200):
            try:
                self._build(cfg, random.Random(f"lab-escape:{cfg.seed}:{attempt}"))
                return
            except GenerationError as e:  # a cramped map or an unlucky puzzle draw: redraw
                last = e
        raise GenerationError(f"could not build {cfg}: {last}")

    def _build(self, cfg: GameConfig, rng: random.Random) -> None:
        self.cfg = cfg
        self.rooms: list[Room] = []
        self.notes: dict[str, Note] = {}
        self.puzzles: list[Puzzle] = []
        self.door_rooms: list[int] = []
        self.far_rooms: list[int] = []
        verbs = LAB_VERBS if cfg.verbs == "lab" else PLAIN_VERBS
        self.verbs = {action: rng.choice(v) if cfg.verbs == "lab" else v[0] for action, v in verbs.items()}
        room_names = rng.sample(ROOMS, len(ROOMS))
        note_names = rng.sample(NOTE_NAMES, len(NOTE_NAMES))
        noise = rng.sample(NOISE_NOTES, len(NOISE_NOTES))
        numbers = rng.sample(range(2, 10), 2 * cfg.doors)
        taken: dict[tuple, int] = {}

        def new_room(pos, segment) -> Room:
            if not room_names:
                raise GenerationError("out of room names")
            name, desc = room_names.pop()
            room = Room(len(self.rooms), name, desc, pos, segment)
            self.rooms.append(room)
            taken[pos] = room.id
            return room

        def free_neighbours(room: Room) -> list[tuple[str, tuple]]:
            out = [(d, (room.pos[0] + dx, room.pos[1] + dy)) for d, (dx, dy) in DIRS.items()]
            return [(d, pos) for d, pos in out if pos not in taken]

        def attach(room: Room, segment: int) -> Room:
            options = free_neighbours(room)
            if not options:
                raise GenerationError("map is cramped")
            d, pos = rng.choice(options)
            other = new_room(pos, segment)
            room.exits[d], other.exits[OPPOSITE[d]] = other.id, room.id
            return other

        def add_note(room: Room, text: str, door: int, role: str) -> None:
            name = note_names.pop()
            self.notes[name] = Note(name, text, door, role)
            room.notes.append(name)

        entry = new_room((0, 0), 0)
        self.start = entry.id
        for i in range(cfg.doors):
            # a spine of `spread` moves: the door at one end, the modifier note at the other
            spine = [entry]
            for _ in range(cfg.spread):
                spine.append(attach(spine[-1], i))
            segment = list(spine)
            for _ in range(rng.randint(0, 2)):
                segment.append(attach(rng.choice(segment), i))
            door_room, far_room = (spine[0], spine[-1]) if rng.random() < 0.5 else (spine[-1], spine[0])
            options = free_neighbours(door_room)
            if not options:
                raise GenerationError("no wall left for the door")
            direction, behind = rng.choice(options)
            door_room.door = (direction, i)
            taken[behind] = -1  # keep the cell behind the door free for the next wing (or the way out)

            kind_label = "Bay" if (cfg.rule == "growth" or (cfg.rule == "mixed" and rng.random() < 0.5)) else "Line"
            sub = GameConfig(**{**asdict(cfg), "rule": "growth" if kind_label == "Bay" else "ratio"})
            puzzle = make_puzzle(rng, sub, f"{kind_label} {numbers[2 * i]}", f"{kind_label} {numbers[2 * i + 1]}")
            self.puzzles.append(puzzle)
            texts = puzzle_texts(puzzle)
            away = [r for r in segment if r is not door_room] or segment
            rng.choice(segment).device = i
            given_rooms = rng.sample(away, min(2, len(away))) * 2
            if "start" in texts:
                add_note(given_rooms[0], texts["start"], i, "start")
            add_note(given_rooms[1], texts["input"], i, "input")
            if "modifier" in texts:
                add_note(far_room, texts["modifier"], i, "modifier")
            if "conversion" in texts:
                add_note(rng.choice(segment), texts["conversion"], i, "conversion")
            for j in range(cfg.distractors):
                if j == 0 and "distractor" in texts:
                    add_note(rng.choice(segment), texts["distractor"], i, "distractor")
                elif j == 1:  # a modifier that belongs to another bay
                    other = (rng.choice([m for m in ("half", "double", "minus", "plus") if not puzzle.modifier or m != puzzle.modifier[0]]), 2)
                    add_note(rng.choice(segment), modifier_text(puzzle.kind, puzzle.distractor_label, other), i, "distractor")
                else:
                    add_note(rng.choice(segment), noise.pop(), i, "noise")
            self.door_rooms.append(door_room.id)
            self.far_rooms.append(far_room.id)
            if i + 1 < cfg.doors:
                del taken[behind]
                entry = new_room(behind, i + 1)

    def distance(self, a: int, b: int, open_doors: Optional[set] = None) -> Optional[int]:
        return self.distances(a, open_doors).get(b)

    def distances(self, a: int, open_doors: Optional[set] = None) -> dict[int, int]:
        """Moves from room a to every room that can be reached through open doors."""
        dist, queue = {a: 0}, deque([a])
        while queue:
            r = self.rooms[queue.popleft()]
            for nxt in self.neighbours(r, open_doors or set()).values():
                if nxt not in dist:
                    dist[nxt] = dist[r.id] + 1
                    queue.append(nxt)
        return dist

    def neighbours(self, room: Room, open_doors: set) -> dict[str, int]:
        out = dict(room.exits)
        if room.door and room.door[1] in open_doors and room.door[1] + 1 < len(self.door_rooms):
            out[room.door[0]] = self.entry_of(room.door[1] + 1)
        for other in self.rooms:  # the way back through an open door
            if other.door and other.door[1] in open_doors and other.door[1] + 1 < len(self.door_rooms):
                if self.entry_of(other.door[1] + 1) == room.id:
                    out[OPPOSITE[other.door[0]]] = other.id
        return out

    def entry_of(self, segment: int) -> int:
        return next(r.id for r in self.rooms if r.segment == segment)


# ---------------------------------------------------------------------------------------------------
# the game
# ---------------------------------------------------------------------------------------------------
INTRO = (
    "You wake up locked inside a research lab. Every locked door has a dial that wants one number. "
    "What you need to work it out is written on notes around the lab, and the machines can be tested. "
    "A safety sign reads: three wrong settings seal the lab for good, and a setting far too high wrecks the machine."
)
WON, LOST = "*** You escaped ***", "*** You have failed ***"
_FILLER = {"the", "a", "an", "to", "at", "on", "of", "for", "with", "in", "into", "hours", "hour", "h", "setting", "valve"}


@dataclass
class Event:
    """What one command did. `useful` is what the one-decision reward uses for commands that are not
    dial entries: the command revealed something new, or moved towards something still unseen."""

    observation: str
    kind: str  # rejected | look | help | move | blocked | read | test | dial_correct | dial_wrong | dial_fatal | over
    reward: float = 0.0  # share of the episode score earned by this command (a door opened)
    useful: bool = False
    door: Optional[int] = None
    attempt: Optional[int] = None  # 1, 2 or 3, for dial entries
    slip: Optional[str] = None


class Game:
    def __init__(self, cfg: GameConfig):
        self.cfg = cfg
        self.world = World(cfg)
        self.room = self.world.start
        self.open_doors: set[int] = set()
        self.visited = {self.room}
        self.read: set[str] = set()  # note names, and "plaque:<door>"
        self.tests: dict[int, set] = {i: set() for i in range(cfg.doors)}
        self.help_seen = False
        self.over = self.won = False
        self.steps = self.rejected = 0
        self.score = 0.0
        self.doors = [
            {"door": i, "kind": p.kind, "family": p.family, "steps": p.steps, "tries": 0, "solved": False, "fatal": False, "entries": []}
            for i, p in enumerate(self.world.puzzles)
        ]

    # -- text ------------------------------------------------------------------------------------
    def intro(self) -> str:
        return f"{INTRO}\n\n{self.describe()}"

    def describe(self) -> str:
        room = self.world.rooms[self.room]
        lines = [f"-= {room.name} =-", room.desc]
        things = [("an " if n[0] in "aeiou" else "a ") + n for n in room.notes]
        if room.device is not None:
            things.append("an incubator" if self.world.puzzles[room.device].kind == "growth" else "a pump")
        if things:
            lines.append("You see: " + (", ".join(things[:-1]) + " and " + things[-1] if len(things) > 1 else things[0]) + ".")
        exits = sorted(self.world.neighbours(room, self.open_doors))
        lines.append("Exits: " + (", ".join(exits) if exits else "none") + ".")
        if room.door:
            d, i = room.door
            lines.append(f"The {d} door stands open." if i in self.open_doors else f"The {d} door is locked. A dial sits beside it.")
        return "\n".join(lines)

    def help(self) -> str:
        v = self.world.verbs
        rows = [
            ("look", "describe the room again"),
            ("go <direction>", "north, south, east or west"),
            (f"{v['read']} <thing>", "read a note, a door plaque or a machine label"),
            (f"{v['test']} <machine> <number>", "run one test on the machine in this room"),
            (f"{v['dial']} <number>", "set the dial of the locked door in this room"),
            ("help", "show this list"),
        ]
        return "Commands that work in this lab:\n" + "\n".join(f"  {c:<26}{d}" for c, d in rows)

    # -- what is still worth looking at ------------------------------------------------------------
    def current_door(self) -> Optional[int]:
        return next((d["door"] for d in self.doors if not d["solved"]), None)

    def _pending(self) -> set[int]:
        """Rooms of the current wing that still hold something unseen."""
        i = self.current_door()
        if i is None or self.over:
            return set()
        out = set()
        for r in self.world.rooms:
            if r.segment != i:
                continue
            unseen = r.id not in self.visited or any(n not in self.read for n in r.notes)
            unseen = unseen or (r.door is not None and f"plaque:{i}" not in self.read)
            unseen = unseen or (r.device == i and len(self.tests[i]) < 2)
            if unseen:
                out.add(r.id)
        return out

    def _goal_distance(self) -> Optional[int]:
        i = self.current_door()
        if i is None:
            return None
        goals = self._pending() or {self.world.door_rooms[i]}
        dist = self.world.distances(self.room, self.open_doors)
        reachable = [dist[g] for g in goals if g in dist]
        return min(reachable) if reachable else None

    # -- one command -----------------------------------------------------------------------------
    def step(self, command: str) -> Event:
        if self.over:
            return Event("The game is over.", "over")
        self.steps += 1
        before = self._goal_distance()
        event = self._execute(command)
        if event.kind == "rejected":
            self.rejected += 1
        if event.kind == "move":
            after = self._goal_distance()
            event.useful = event.useful or (before is not None and after is not None and after < before)
        self.score += event.reward
        return event

    def _reject(self, text: str) -> Event:
        return Event(text, "rejected")

    def _execute(self, command: str) -> Event:
        words = re.findall(r"[a-z0-9]+", command.lower())
        if not words:
            return self._reject("Say something.")
        verb, rest = words[0], [w for w in words[1:] if w not in _FILLER]
        v = self.world.verbs
        # lab verbs: only the one this lab uses; plain verbs: the obvious synonyms all work
        accepted = {a: (v[a],) if self.cfg.verbs == "lab" else PLAIN_VERBS[a] for a in v}
        if verb in ("look", "l") and not rest:
            return Event(self.describe(), "look")
        if verb == "help":
            first, self.help_seen = not self.help_seen, True
            return Event(self.help(), "help", useful=first)
        if verb == "go" or (verb in DIR_ALIASES and not rest):
            return self._go(verb if verb != "go" else (rest[0] if rest else ""))
        if verb in accepted["read"]:
            return self._read(rest)
        if verb in accepted["test"]:
            return self._test(rest)
        if verb in accepted["dial"]:
            return self._dial(rest)
        return self._reject(f'I don\'t know the verb "{verb}".')

    def _go(self, word: str) -> Event:
        d = DIR_ALIASES.get(word)
        if d is None:
            return self._reject("Go where? Give a direction: north, south, east or west.")
        room = self.world.rooms[self.room]
        target = self.world.neighbours(room, self.open_doors).get(d)
        if target is None:
            if room.door and room.door[0] == d:
                return Event(f"The {d} door is locked. Its dial is waiting for a number.", "blocked")
            return Event("You can't go that way.", "blocked")
        self.room = target
        new = target not in self.visited
        self.visited.add(target)
        return Event(self.describe(), "move", useful=new)

    def _read(self, rest: list[str]) -> Event:
        room = self.world.rooms[self.room]
        if not rest:
            return self._reject("Read what?")
        if room.door and set(rest) & {"door", "plaque", "dial", "sign"}:
            key = f"plaque:{room.door[1]}"
            new = key not in self.read
            self.read.add(key)
            return Event(puzzle_texts(self.world.puzzles[room.door[1]])["plaque"], "read", useful=new, door=room.door[1])
        if room.device is not None and set(rest) & {"incubator", "pump", "machine", "label"}:
            return Event(puzzle_texts(self.world.puzzles[room.device])["device"], "read", door=room.device)
        matches = [n for n in room.notes if set(rest) <= set(n.split())]
        if len(matches) == 1:
            note = self.world.notes[matches[0]]
            new = note.name not in self.read
            self.read.add(note.name)
            return Event(f"The {note.name} says: {note.text}", "read", useful=new, door=note.door)
        if len(matches) > 1:
            return self._reject("Which one? " + ", ".join(f"the {n}" for n in matches) + ".")
        return self._reject("You see no such thing here.")

    def _test(self, rest: list[str]) -> Event:
        room = self.world.rooms[self.room]
        if room.device is None:
            return self._reject("There is no machine to test here.")
        puzzle = self.world.puzzles[room.device]
        allowed = TEST_INPUTS[puzzle.kind]
        numbers = [int(w) for w in rest if w.isdigit()]
        if not numbers or numbers[0] not in allowed:
            return self._reject(f"The machine takes one number from {allowed[0]} to {allowed[-1]}.")
        seen = self.tests[room.device]
        new = numbers[0] not in seen and len(seen) < 2
        seen.add(numbers[0])
        return Event(reading_text(puzzle, numbers[0]), "test", useful=new, door=room.device)

    def _dial(self, rest: list[str]) -> Event:
        room = self.world.rooms[self.room]
        if room.door is None:
            return self._reject("There is no dial in this room.")
        d, i = room.door
        if i in self.open_doors:
            return self._reject("That door is already open.")
        numbers = [int(w) for w in rest if w.isdigit()]
        if not numbers:
            return self._reject("The dial takes a whole number.")
        value, puzzle, record = numbers[0], self.world.puzzles[i], self.doors[i]
        attempt = record["tries"] + 1
        record["tries"] = attempt
        if value == puzzle.answer:
            record["solved"] = True
            record["entries"].append({"value": value, "outcome": "correct", "slip": None})
            self.open_doors.add(i)
            reward = TRY_REWARDS[attempt - 1] / self.cfg.doors
            text = f"You set the dial to {value}. The gauge settles in the green and the {d} door unlocks."
            if i + 1 == self.cfg.doors:
                self.over = self.won = True
                text += f" Daylight. You walk out of the lab.\n{WON}"
            return Event(text, "dial_correct", reward=reward, useful=True, door=i, attempt=attempt)
        slip = puzzle.slips.get(value, "other")
        reading = "LOW" if value < puzzle.answer else "HIGH"
        if value > FATAL_FACTOR * puzzle.answer:
            self.over, record["fatal"] = True, True
            record["entries"].append({"value": value, "outcome": "fatal_high", "slip": slip})
            wreck = ("The incubator overfills, the culture foams over and floods the bay."
                     if puzzle.kind == "growth" else "The pump screams and the relief valve bursts.")
            return Event(f"You set the dial to {value}. {wreck}\n{LOST}", "dial_fatal", door=i, attempt=attempt, slip=slip)
        record["entries"].append({"value": value, "outcome": reading.lower(), "slip": slip})
        text = f"You set the dial to {value}. The gauge beside it reads {reading}. The door stays shut. "
        if attempt >= MAX_TRIES:
            self.over, record["fatal"] = True, True
            return Event(text + f"The third warning lamp lights and the lab seals itself.\n{LOST}", "dial_fatal", door=i, attempt=attempt, slip=slip)
        return Event(text + f"Warning lamp {attempt} of {MAX_TRIES} is lit.", "dial_wrong", door=i, attempt=attempt, slip=slip)

    # -- result ----------------------------------------------------------------------------------
    def metrics(self) -> dict:
        attempted = [d for d in self.doors if d["tries"]]
        return {
            "norm_score": round(self.score, 6),
            "won": self.won,
            "lost": self.over and not self.won,
            "step_count": self.steps,
            "rejected_commands": self.rejected,
            "help_used": self.help_seen,
            "doors_solved": sum(d["solved"] for d in self.doors),
            "doors_attempted": len(attempted),
            "first_try_correct": sum(d["solved"] and d["tries"] == 1 for d in self.doors),
            "doors": [dict(d, entries=list(d["entries"])) for d in self.doors],
        }
