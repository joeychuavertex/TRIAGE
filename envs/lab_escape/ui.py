#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Play Lab Escape in the browser. Standard library only, no NeMo Gym needed.

    python ui.py                    # serves http://127.0.0.1:8765 and opens it
    python ui.py --port 9000 --no-browser

The page is `ui.html`. The game itself still runs in `game.py`: the page sends the game settings and
every command typed or clicked so far, and the server replays them and returns what the player may
see. The server keeps nothing between requests, so a reload or a restart resumes the same game.
Answers and slip names are only sent once the game is over.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from game import (  # noqa: E402
    FATAL_FACTOR, MAX_TRIES, TEST_INPUTS, Game, GameConfig, GenerationError, apply_modifier,
)

PAGE = Path(__file__).with_name("ui.html")
MAX_COMMANDS = 2000
MAX_BODY = 1_000_000


def _derivation(p) -> str:
    """How a door's answer is worked out, for the debrief."""
    x = apply_modifier(p.modifier, p.u)
    unit = "h" if p.kind == "growth" else ""
    given = f"{p.u}{unit}"
    if p.modifier:
        name, d = p.modifier
        change = {"half": "halved", "double": "doubled", "minus": f"minus {d}", "plus": f"plus {d}"}[name]
        given += f" {change} = {x}{unit}"
    q = p.params
    if p.family == "exponential":
        rule, calc = f"x{q['r']} per hour", f"{q['start']} x {q['r']}^{x}"
    elif p.family == "linear":
        per_hour = q["k"]
        rule, calc = f"+{per_hour} per hour", f"{q['start']} + {per_hour} x {x}"
    elif p.family == "direct":
        rule, calc = f"{q['c']} kPa per valve step", f"{q['c']} x {x}"
    else:
        rule, calc = f"pressure x valve setting = {q['K']}", f"{q['K']} / {x}"
    if p.divisor:
        calc = f"({calc}) / {p.divisor}"
    return f"Rule: {rule}. Input: {given}. {calc} = {p.answer}."


def play(config: dict, commands: list[str]) -> dict:
    """Replay `commands` on the game `config` describes and return everything the page shows."""
    cfg = GameConfig.from_dict(config)
    game = Game(cfg)
    world = game.world
    transcript = [{"command": None, "text": game.intro(), "kind": "intro", "reward": 0}]
    notebook, noted = [], set()
    for command in commands[:MAX_COMMANDS]:
        if game.over:
            break
        where = world.rooms[game.room].name
        event = game.step(str(command)[:200])
        transcript.append({"command": command, "text": event.observation, "kind": event.kind, "reward": event.reward})
        if event.kind in ("read", "test") and event.observation not in noted:
            noted.add(event.observation)
            notebook.append({"kind": event.kind, "text": event.observation, "room": where})

    def door_view(room):
        if room.door is None:
            return None
        direction, i = room.door
        return {"direction": direction, "index": i, "open": i in game.open_doors,
                "plaque_read": f"plaque:{i}" in game.read}

    here = world.rooms[game.room]
    device = None
    if here.device is not None:
        kind = world.puzzles[here.device].kind
        device = {"name": "incubator" if kind == "growth" else "pump", "inputs": list(TEST_INPUTS[kind]),
                  "unit": "h" if kind == "growth" else ""}
    rooms = []
    for r in world.rooms:
        if r.id not in game.visited:
            continue
        exits = world.neighbours(r, game.open_doors)
        rooms.append({
            "id": r.id, "name": r.name, "pos": list(r.pos), "door": door_view(r),
            "exits": {d: (t if t in game.visited else None) for d, t in exits.items()},
            "unread": sum(n not in game.read for n in r.notes), "device": r.device is not None,
        })
    doors = [{"tries": d["tries"], "solved": d["solved"], "fatal": d["fatal"],
              "entries": [{"value": e["value"], "outcome": e["outcome"]} for e in d["entries"]]}
             for d in game.doors]
    state = {
        "config": {k: getattr(cfg, k) for k in cfg.__dataclass_fields__},
        "commands": [t["command"] for t in transcript[1:]],
        "transcript": transcript,
        "notebook": notebook,
        "room": {
            "id": here.id, "name": here.name, "desc": here.desc, "door": door_view(here), "device": device,
            "notes": [{"name": n, "read": n in game.read} for n in here.notes],
            "exits": sorted(world.neighbours(here, game.open_doors)),
        },
        "rooms": rooms,
        "doors": doors,
        "verbs": world.verbs,
        "help_seen": game.help_seen,
        "max_tries": MAX_TRIES,
        "score": round(game.score, 6),
        "steps": game.steps,
        "over": game.over,
        "won": game.won,
    }
    if game.over:  # the debrief: only now do answers and slip names leave the server
        m = game.metrics()
        state["debrief"] = {
            "rejected": m["rejected_commands"], "first_try_correct": m["first_try_correct"],
            "doors": [{
                "label": p.label, "answer": p.answer, "fatal_above": FATAL_FACTOR * p.answer,
                "derivation": _derivation(p), "entries": m["doors"][i]["entries"],
                "slips": [{"value": v, "name": n} for v, n in sorted(p.slips.items())],
            } for i, p in enumerate(world.puzzles)],
        }
    return state


class Handler(BaseHTTPRequestHandler):
    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, payload: dict) -> None:
        self._send(status, json.dumps(payload).encode(), "application/json")

    def do_GET(self) -> None:
        if self.path.split("?")[0] in ("/", "/index.html"):
            self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        else:
            self._send(404, b"not found", "text/plain")

    def do_POST(self) -> None:
        if self.path != "/api/play":
            return self._send(404, b"not found", "text/plain")
        try:
            length = int(self.headers.get("Content-Length", 0))
            if length > MAX_BODY:
                return self._json(413, {"error": "request too large"})
            body = json.loads(self.rfile.read(length) or b"{}")
            config, commands = body.get("config") or {}, body.get("commands") or []
            if not isinstance(config, dict) or not isinstance(commands, list):
                raise ValueError("config must be an object and commands a list")
            self._json(200, play(config, commands))
        except (ValueError, TypeError, GenerationError) as e:
            self._json(400, {"error": str(e)})

    def log_message(self, *args) -> None:  # one request per command: keep the terminal quiet
        pass


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true", help="do not open the page")
    a = ap.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    url = f"http://127.0.0.1:{a.port}"
    print(f"Lab Escape is at {url}  (Ctrl-C stops it)")
    if not a.no_browser:
        threading.Timer(0.3, webbrowser.open, [url]).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print()


if __name__ == "__main__":
    main()
