# SPDX-License-Identifier: Apache-2.0
"""Chain-and-Choose resources server for NeMo Gym.

A single-step, verifiable multiple-choice game. Each task needs a chain of
dependent steps (scaling laws, unit conversion, reaction bookkeeping) and every
distractor is the result of one named mistake. See generator.py.

Reward contract (identical to how GPQA is graded in NeMo Gym's
``lenient_answer_colon_md`` mode, so the skill transfers 1:1):
    1.0  the last ``Answer: X`` line (after any <think> block) names the gold letter
    0.0  wrong letter, no parsable answer, or the response was truncated mid-thought

The verify response also reports ``chosen_error_model``: *which* mistake the
model made when it was wrong. Aggregated over a run, that tells you whether
training is actually removing "skipped a step" errors or just shifting them.
"""

import re
from pathlib import Path
from typing import Any, ClassVar, Optional

from pydantic import ConfigDict

from nemo_gym.base_resources_server import (
    BaseResourcesServerConfig,
    BaseVerifyRequest,
    BaseVerifyResponse,
    ReverifyMode,
    SimpleResourcesServer,
)
from nemo_gym.verifier_fixture import VerifierFixture


LETTERS = ("A", "B", "C", "D")

_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_OPEN_THINK = re.compile(r"<think>.*\Z", re.DOTALL | re.IGNORECASE)
# "Answer: C", "**Answer:** (C)", "Final Answer: [C]", "answer：C"
_ANSWER_LINE = re.compile(r"answer\s*\**\s*[:：]\s*\**\s*[\(\[\{]?\s*([A-D])\b", re.IGNORECASE)
_BOXED = re.compile(r"\\boxed\{\s*(?:\\text\{)?\s*([A-D])\s*\}?\s*\}")


def visible_text(raw: str) -> str:
    """Drop reasoning. A closed <think> block is removed; an unclosed one means the
    model ran out of budget while thinking, so nothing after it counts."""
    text = _THINK_BLOCK.sub("", raw)
    return _OPEN_THINK.sub("", text)


def extract_letter(raw: str) -> Optional[str]:
    text = visible_text(raw)
    matches = _ANSWER_LINE.findall(text)
    if matches:
        return matches[-1].upper()
    boxed = _BOXED.findall(text)
    if boxed:
        return boxed[-1].upper()
    return None


class ChainAndChooseResourcesServerConfig(BaseResourcesServerConfig):
    # Scoring only depends on the saved request/response, so rollouts can be re-verified offline.
    REVERIFY_MODE: ClassVar[ReverifyMode] = ReverifyMode.STATELESS


class ChainAndChooseVerifyRequest(BaseVerifyRequest):
    model_config = ConfigDict(extra="allow")
    expected_answer: str
    metadata: Optional[dict[str, Any]] = None


class ChainAndChooseVerifyResponse(BaseVerifyResponse):
    model_config = ConfigDict(extra="allow")
    expected_answer: str
    extracted_answer: Optional[str]
    format_ok: bool
    chosen_error_model: Optional[str]
    generator: Optional[str]
    n_steps: Optional[int]


def _response_text(response: Any) -> str:
    """Concatenate assistant message text from a Responses API object."""
    parts: list[str] = []
    for item in getattr(response, "output", None) or []:
        if getattr(item, "type", None) != "message":
            continue
        content = getattr(item, "content", None)
        if isinstance(content, str):
            parts.append(content)
            continue
        for c in content or []:
            if getattr(c, "type", None) == "output_text":
                parts.append(c.text)
    return "\n".join(parts)


class ChainAndChooseVerifier:
    async def verify(self, body: ChainAndChooseVerifyRequest) -> ChainAndChooseVerifyResponse:
        text = _response_text(body.response)
        pred = extract_letter(text)
        gold = body.expected_answer.strip().upper()
        meta = body.metadata or {}
        error_models = meta.get("error_models") or {}
        reward = 1.0 if pred is not None and pred == gold else 0.0
        if pred is None:
            chosen = "no_answer"
        else:
            chosen = error_models.get(pred, "correct" if pred == gold else "unknown")
        return ChainAndChooseVerifyResponse(
            **body.model_dump(exclude={"expected_answer"}),
            reward=reward,
            expected_answer=gold,
            extracted_answer=pred,
            format_ok=pred is not None,
            chosen_error_model=chosen,
            generator=meta.get("generator"),
            n_steps=meta.get("n_steps"),
        )


class ChainAndChooseResourcesServer(ChainAndChooseVerifier, SimpleResourcesServer):
    ray_enabled = False

    config: ChainAndChooseResourcesServerConfig


VERIFIER_FIXTURE = VerifierFixture(
    server_factory=ChainAndChooseVerifier,
    request_model=ChainAndChooseVerifyRequest,
    cases_path=Path(__file__).parent / "tests" / "verifier_cases.jsonl",
)


if __name__ == "__main__":
    ChainAndChooseResourcesServer.run_webserver()
