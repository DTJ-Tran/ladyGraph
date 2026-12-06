"""Use one decider for `pick` and another for `score`.

DecisionLite is good at `pick` over a fixed option set and cannot `score` per query, while an LLM judge can do both
but is slower. The composite lets the index use each for what it does well.
"""
from __future__ import annotations

from collections.abc import Sequence

from ladygraph.decision.base import Decider, Option, Pick, PickSpec, Preparable


class CompositeDecider:
    def __init__(self, picker: Decider, scorer: Decider):
        self.picker, self.scorer = picker, scorer
        self.model = f"{picker.model}+{scorer.model}"

    def prepare(self, specs: Sequence[PickSpec]) -> None:
        if isinstance(self.picker, Preparable):
            self.picker.prepare(specs)

    async def apick(self, text: str, options: Sequence[Option], *, allow_other: bool = True,
                    instructions: str = "") -> Pick:
        return await self.picker.apick(text, options, allow_other=allow_other, instructions=instructions)

    def pick(self, text: str, options: Sequence[Option], *, allow_other: bool = True,
             instructions: str = "") -> Pick:
        return self.picker.pick(text, options, allow_other=allow_other, instructions=instructions)

    async def ascore(self, query: str, texts: Sequence[str]) -> list[float]:
        return await self.scorer.ascore(query, texts)

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        return self.scorer.score(query, texts)
