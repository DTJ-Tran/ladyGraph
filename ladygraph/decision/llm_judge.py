"""A decider that asks an LLM to rate the options, through the `LlmClient` Protocol.

Any model behind `LlmClient` works (Gemini, a LiteLLM endpoint, Gemma on Modal). The model rates every option from
0 to 10 in one structured answer. The adapter turns the ratings into probabilities with a fixed rule, so the same
ratings always give the same `Pick`.

The rule for 'none of the options': it gets the weight `10 - best rating`, so the best option must be rated 5 or
more to beat it. Ties go to an option. Options keep the order the caller gave, which is not shuffled, because the
index must be reproducible; the model may still lean toward the first option.
"""
from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
from typing import Annotated

from pydantic import BaseModel, Field, create_model

from ladygraph.decision.base import OTHER, DecisionError, Option, Pick, check_options
from ladygraph.llm.base import LlmClient, LlmError

Rating = Annotated[int, Field(ge=0, le=10)]

_PICK_SYSTEM = """You sort a short English text into one of several numbered options.
Rate how well the text fits each option, from 0 (does not fit at all) to 10 (fits exactly).
Rate every option, in the order given. Judge only by the option descriptions.{instructions}
Answer as JSON with exactly {n} ratings, one per option. For example, for 3 options: {{"ratings": [8, 1, 0]}}"""

_SCORE_SYSTEM = """You rank short English texts by how well each one answers a question.
Rate each text from 0 (irrelevant or wrong) to 10 (directly answers the question).
A text that only mentions the topic without answering is at most 4. Rate every text, in the order given.
Answer as JSON with exactly {n} ratings, one per text. For example, for 3 texts: {{"ratings": [9, 2, 0]}}"""


@lru_cache(maxsize=64)
def ratings_model(n: int) -> type[BaseModel]:
    """An answer schema with exactly `n` ratings, each 0 to 10."""
    return create_model(
        f"Ratings{n}",
        ratings=(list[Rating], Field(min_length=n, max_length=n, description=f"{n} ratings from 0 to 10, in order")),
    )


def _numbered(items: Sequence[str]) -> str:
    return "\n".join(f"{i}. {item}" for i, item in enumerate(items, 1))


def pick_from_ratings(options: Sequence[Option], ratings: Sequence[int], allow_other: bool) -> Pick:
    """The fixed rule from ratings to a `Pick`. Public so adapters and tests can share it."""
    weights = [float(r) for r in ratings]
    keys = [o.key for o in options]
    if allow_other:
        weights.append(10.0 - max(weights))
        keys.append(OTHER)
    total = sum(weights)
    if total == 0:                                        # only possible without 'other': every option rated 0
        weights, total = [1.0] * len(weights), float(len(weights))
    probabilities = {k: w / total for k, w in zip(keys, weights)}
    winner = max(range(len(weights)), key=lambda i: (weights[i], -i))     # ties go to the earliest entry
    key = None if keys[winner] == OTHER else keys[winner]
    return Pick(key=key, probabilities=probabilities, confidence=probabilities[keys[winner]])


class LlmJudgeDecider:
    """`Decider` over any `LlmClient`. `LlmError` becomes `DecisionError`."""

    def __init__(self, llm: LlmClient, *, max_texts: int = 40):
        self.llm = llm
        self.max_texts = max_texts
        self.model = f"llm-judge/{llm.model}"

    # ---- pick
    @staticmethod
    def _pick_request(text: str, options: Sequence[Option], instructions: str) -> tuple[str, str]:
        extra = f"\n{instructions.strip()}" if instructions.strip() else ""
        system = _PICK_SYSTEM.format(n=len(options), instructions=extra)
        return system, f"Text: {text}\n\nOptions:\n{_numbered([o.description for o in options])}"

    async def apick(self, text: str, options: Sequence[Option], *, allow_other: bool = True,
                    instructions: str = "") -> Pick:
        check_options(options, allow_other)
        system, prompt = self._pick_request(text, options, instructions)
        try:
            reply = await self.llm.acomplete(system, prompt, ratings_model(len(options)))
        except LlmError as exc:
            raise DecisionError(f"the judge model failed: {exc}") from exc
        return pick_from_ratings(options, reply.ratings, allow_other)

    def pick(self, text: str, options: Sequence[Option], *, allow_other: bool = True,
             instructions: str = "") -> Pick:
        check_options(options, allow_other)
        system, prompt = self._pick_request(text, options, instructions)
        try:
            reply = self.llm.complete(system, prompt, ratings_model(len(options)))
        except LlmError as exc:
            raise DecisionError(f"the judge model failed: {exc}") from exc
        return pick_from_ratings(options, reply.ratings, allow_other)

    # ---- score
    def _score_request(self, query: str, texts: Sequence[str]) -> tuple[str, str]:
        if len(texts) > self.max_texts:
            raise ValueError(f"score takes at most {self.max_texts} texts per call, got {len(texts)}; "
                             "one call is the only unit whose scores can be compared")
        return _SCORE_SYSTEM.format(n=len(texts)), f"Question: {query}\n\nTexts:\n{_numbered(texts)}"

    async def ascore(self, query: str, texts: Sequence[str]) -> list[float]:
        if not texts:
            return []
        system, prompt = self._score_request(query, texts)
        try:
            reply = await self.llm.acomplete(system, prompt, ratings_model(len(texts)))
        except LlmError as exc:
            raise DecisionError(f"the judge model failed: {exc}") from exc
        return [r / 10 for r in reply.ratings]

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        if not texts:
            return []
        system, prompt = self._score_request(query, texts)
        try:
            reply = self.llm.complete(system, prompt, ratings_model(len(texts)))
        except LlmError as exc:
            raise DecisionError(f"the judge model failed: {exc}") from exc
        return [r / 10 for r in reply.ratings]
