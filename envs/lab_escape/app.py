# SPDX-License-Identifier: Apache-2.0
"""Lab Escape resources server for NeMo Gym. The game itself is in game.py.

Two ways to use one game, two agents:

**Whole episodes** (``lab_escape_gymnasium_agent``, endpoints /reset and /step). The model plays a
game from the first room to the way out. Reward, as a share of the doors in the game:

    door opened on the first entry 1.0, on the second 0.5, on the third 0.25
    a fatal entry (far too high, or a third wrong one) ends the game with 0 for that door

Use it to measure: first-try accuracy, correction rate after feedback, which slips are made.

**One decision** (``lab_escape_simple_agent``, endpoint /verify). The prompt is a game in progress:
the system prompt, then observations and commands up to some point. The model gives the next
command only. The server replays the game to that point, applies the command, and scores it:

    a dial entry      1.0 / 0.5 / 0.25 if correct on this door's first / second / third entry, else 0
    any other command `step_reward` (0.2) if it revealed something new or moved towards something
                      still unseen in this wing, else 0

Use it for GRPO. To reward a command by what follows it instead, see chain.py (the Unsloth trainer's
`--lab-chain-steps`). A whole episode in thinking mode cannot be trained on as it is: GRPO needs each
rollout to be one unbroken token sequence, and Qwen3's chat template drops the reasoning of earlier
turns from the prompt once the next observation arrives. One decision is one model call, so that
problem does not arise, and every sample in a GRPO group faces exactly the same game state.
"""

from typing import Any, Optional

from fastapi import FastAPI, HTTPException, Request
from pydantic import ConfigDict

from nemo_gym.base_resources_server import BaseResourcesServerConfig, BaseVerifyRequest, BaseVerifyResponse
from nemo_gym.openai_utils import NeMoGymResponse
from nemo_gym.server_utils import SESSION_ID_KEY
from resources_servers.gymnasium import GymnasiumServer, extract_text
from resources_servers.lab_escape.chain import score_step
from resources_servers.lab_escape.game import Game, GameConfig, clean_command


class LabEscapeResourcesServerConfig(BaseResourcesServerConfig):
    max_episode_steps: int = 60  # whole episodes; a row's own max_episode_steps wins
    step_reward: float = 0.2  # one decision: a useful command that is not a dial entry


class LabEscapeVerifyRequest(BaseVerifyRequest):
    model_config = ConfigDict(extra="allow")
    game: dict[str, Any]
    state_kind: Optional[str] = None


class LabEscapeVerifyResponse(BaseVerifyResponse):
    model_config = ConfigDict(extra="allow")
    command: str
    outcome: str  # dial_correct | dial_wrong | dial_fatal | useful | not_useful | rejected | invalid_state
    slip: Optional[str] = None
    attempt: Optional[int] = None
    puzzle_kind: Optional[str] = None
    puzzle_family: Optional[str] = None


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    parts = []
    for c in content or []:
        parts.append(c.get("text", "") if isinstance(c, dict) else getattr(c, "text", "") or "")
    return "".join(parts)


def prefix_commands(input_messages: Any) -> list[str]:
    """The commands already played: the assistant messages of the prompt, in order."""
    if isinstance(input_messages, str):
        return []
    out = []
    for m in input_messages:
        role = m.get("role") if isinstance(m, dict) else getattr(m, "role", None)
        if role == "assistant":
            content = m.get("content") if isinstance(m, dict) else getattr(m, "content", None)
            out.append(clean_command(_text(content)))
    return out


def score_decision(game_cfg: dict, prefix: list[str], command: str, step_reward: float) -> dict:
    """Replay a game to a point, apply one command, and score it. Depends on nothing else."""
    game = Game(GameConfig.from_dict(game_cfg))
    for c in prefix:
        game.step(c)
    if game.over:
        return {"reward": 0.0, "outcome": "invalid_state"}
    return score_step(game, command, step_reward)[0]


class LabEscapeVerifier:
    step_reward: float = 0.2

    async def verify(self, body: LabEscapeVerifyRequest) -> LabEscapeVerifyResponse:
        command = clean_command(extract_text(body.response))
        step_reward = getattr(getattr(self, "config", None), "step_reward", self.step_reward)
        try:
            result = score_decision(body.game, prefix_commands(body.responses_create_params.input), command, step_reward)
        except (TypeError, ValueError) as e:
            raise HTTPException(status_code=400, detail=f"bad Lab Escape row: {e}")
        return LabEscapeVerifyResponse(**body.model_dump(), command=command, **result)


class LabEscapeResourcesServer(LabEscapeVerifier, GymnasiumServer):
    ray_enabled = False
    config: LabEscapeResourcesServerConfig

    def setup_webserver(self) -> FastAPI:
        app = super().setup_webserver()  # /reset, /step, /aggregate_metrics
        app.post("/seed_session")(self.seed_session)
        app.post("/verify")(self.verify)
        app.post("/close")(self._close_endpoint)
        return app

    async def _close_endpoint(self, request: Request) -> dict:
        await self.close_session(request.session.get(SESSION_ID_KEY))
        return {}

    async def reset(self, metadata: dict, session_id: Optional[str] = None) -> tuple[Optional[str], dict]:
        if session_id is None:
            raise HTTPException(status_code=400, detail="Missing session id.")
        try:
            game = Game(GameConfig.from_dict(metadata.get("game") or {}))
        except (TypeError, ValueError) as e:
            raise HTTPException(status_code=400, detail=f"bad Lab Escape row: {e}")
        limit = int(metadata.get("max_episode_steps") or self.config.max_episode_steps)
        self.session_state[session_id] = {"game": game, "limit": limit}
        # the agent calls /close after every episode, also when a model call fails half way
        return game.intro(), {"supports_explicit_close": True}

    async def step(
        self, action: NeMoGymResponse, metadata: dict, session_id: Optional[str] = None
    ) -> tuple[Optional[str], float, bool, bool, dict]:
        state = self.session_state.get(session_id)
        if state is None:
            raise HTTPException(status_code=400, detail="Session not initialized. Call /reset first.")
        game: Game = state["game"]
        event = game.step(clean_command(extract_text(action)))
        truncated = (not game.over) and game.steps >= state["limit"]
        info = game.metrics() | {"game": game.cfg.__dict__ | {}, "last_event": event.kind}
        return event.observation, event.reward, game.over, truncated, info


if __name__ == "__main__":
    LabEscapeResourcesServer.run_webserver()
