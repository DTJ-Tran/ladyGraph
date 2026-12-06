"""A scripted decider for tests: no model, no network."""
from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
from typing import Any

from ladygraph.decision.base import OTHER, Option, Pick, check_options

PickReply = Pick | Exception | Callable[[str, Sequence[Option], bool], Pick]
ScoreReply = list[float] | Exception | Callable[[str, Sequence[str]], list[float]]


class FakeDecider:
    """Returns canned replies in order and records every request.

    A pick reply is a `Pick`, an exception to raise, or a function of (text, options, allow_other).
    A score reply is a list of floats, an exception, or a function of (query, texts).
    """

    def __init__(self, picks: list[PickReply] | None = None, scores: list[ScoreReply] | None = None,
                 model: str = "fake/decider"):
        self.model = model
        self.picks: list[PickReply] = list(picks or [])
        self.scores: list[ScoreReply] = list(scores or [])
        self.pick_requests: list[dict[str, Any]] = []
        self.score_requests: list[dict[str, Any]] = []

    @classmethod
    def choosing(cls, key: str | None, options: Sequence[Option], *, allow_other: bool = True) -> Pick:
        """A confident `Pick` for `key` (None means 'other'), with the rest of the probability spread evenly."""
        keys = [o.key for o in options] + ([OTHER] if allow_other else [])
        winner = key if key is not None else OTHER
        rest = [k for k in keys if k != winner]
        probabilities = {k: (0.8 if k == winner else 0.2 / len(rest)) for k in keys} if rest else {winner: 1.0}
        return Pick(key=key, probabilities=probabilities, confidence=probabilities[winner])

    async def apick(self, text: str, options: Sequence[Option], *, allow_other: bool = True,
                    instructions: str = "") -> Pick:
        check_options(options, allow_other)
        self.pick_requests.append({"text": text, "options": list(options), "allow_other": allow_other,
                                   "instructions": instructions})
        if not self.picks:
            raise AssertionError("FakeDecider has no pick reply left for this request")
        reply = self.picks.pop(0)
        if isinstance(reply, Exception):
            raise reply
        if callable(reply):
            reply = reply(text, options, allow_other)
        if reply.key is None and not allow_other:
            raise AssertionError("reply says 'other' but the request did not allow it")
        return reply

    def pick(self, text: str, options: Sequence[Option], *, allow_other: bool = True,
             instructions: str = "") -> Pick:
        return asyncio.run(self.apick(text, options, allow_other=allow_other, instructions=instructions))

    async def ascore(self, query: str, texts: Sequence[str]) -> list[float]:
        self.score_requests.append({"query": query, "texts": list(texts)})
        if not self.scores:
            raise AssertionError("FakeDecider has no score reply left for this request")
        reply = self.scores.pop(0)
        if isinstance(reply, Exception):
            raise reply
        if callable(reply):
            reply = reply(query, texts)
        if len(reply) != len(texts):
            raise AssertionError(f"reply has {len(reply)} scores for {len(texts)} texts")
        return list(reply)

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        return asyncio.run(self.ascore(query, texts))
