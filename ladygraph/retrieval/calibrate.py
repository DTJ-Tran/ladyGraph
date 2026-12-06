"""Choosing `SearchConfig.min_cosine` for one embedder and one index.

A cosine has no fixed meaning: the same cut-off that separates "answerable" from "off-topic" with one embedder can refuse
everything with another, and an index with different concepts shifts every value. So the cut-off is measured, not guessed.
Give `calibrate` a few questions the index must NOT answer, and, if you have them, a few it must. It reports the highest
best-match cosine of the first group, the lowest of the second, and a suggested cut-off just above the first.

    result = calibrate(searcher, "finance", off_topic=["gold price today", "how to bake bread"], on_topic=[...])
    print(result.summary())
    searcher = Searcher(store, decider, embedder, config=SearchConfig(min_cosine=result.suggested))

Questions that share the domain's own vocabulary (an HR question in a finance index) score high even though they are off
topic. Put some of those in `off_topic`: they decide the cut-off, and if they overlap with `on_topic` the report says so.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from ladygraph.core.query import Query
from ladygraph.retrieval.searcher import Searcher


@dataclass(frozen=True)
class Calibration:
    off: dict[str, float]                  # off-topic question -> best cosine
    on: dict[str, float]                   # on-topic question -> best cosine
    suggested: float                       # the highest off-topic cosine plus the margin
    separable: bool | None                 # None without on-topic questions; True when every one is above `suggested`

    @property
    def off_max(self) -> float:
        return max(self.off.values())

    @property
    def on_min(self) -> float | None:
        return min(self.on.values()) if self.on else None

    @property
    def refused_on_topic(self) -> list[str]:
        return [q for q, c in self.on.items() if c < self.suggested]

    def summary(self) -> str:
        lines = [f"{len(self.off)} off-topic questions: best cosine up to {self.off_max:.2f}"]
        if self.on:
            lines.append(f"{len(self.on)} on-topic questions: best cosine from {self.on_min:.2f}")
        lines.append(f"suggested min_cosine: {self.suggested:.2f}")
        if self.separable is False:
            lines.append(f"the groups overlap: {len(self.refused_on_topic)} on-topic question(s) would be refused: "
                         + "; ".join(q[:60] for q in self.refused_on_topic))
        elif self.separable:
            lines.append(f"every on-topic question is above it, with a gap of {self.on_min - self.suggested:.2f}")
        return "\n".join(lines)


def calibrate(searcher: Searcher, scope: str, off_topic: Sequence[str], on_topic: Sequence[str] = (),
              margin: float = 0.02) -> Calibration:
    if not off_topic:
        raise ValueError("give at least one question that the index must not answer")

    def best(text: str) -> float:
        value = searcher.best_cosine(Query(scope=scope, text=text))
        if value is None:
            raise ValueError("calibration needs an embedder and a scope with concepts that can be served")
        return value

    off = {q: best(q) for q in off_topic}
    on = {q: best(q) for q in on_topic}
    suggested = max(off.values()) + margin
    return Calibration(off=off, on=on, suggested=suggested,
                       separable=None if not on else min(on.values()) >= suggested)
