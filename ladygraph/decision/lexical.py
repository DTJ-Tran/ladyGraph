"""A decider that works from the words in the text, with no model and no network.

It compares the text with each option through an embedder (by default the lexical `HashEmbedder`), turns the
similarities into probabilities with a softmax, and gives 'none of the options' a fixed similarity to beat. It
knows nothing about meaning: "tiếp khách" and "entertaining guests" look unrelated to it.

Use it for tests, for dry runs, and as the floor a real decider has to beat. Do not use it to judge quality.
"""
from __future__ import annotations

import asyncio
import math
from collections.abc import Sequence

from ladygraph.core.pipeline import Embedder
from ladygraph.decision.base import OTHER, Option, Pick, check_options
from ladygraph.embedding import HashEmbedder, cosine


class LexicalDecider:
    def __init__(self, embedder: Embedder | None = None, *, temperature: float = 12.0, other_similarity: float = 0.3):
        self.embedder = embedder or HashEmbedder(256)
        self.temperature = temperature              # higher is more decisive
        self.other_similarity = other_similarity    # an option must be more similar than this to beat 'none'
        self.model = f"lexical/{self.embedder.model}"

    @staticmethod
    def _option_text(option: Option) -> str:
        return f"{option.label}. {option.description}" if option.label else option.description

    def pick(self, text: str, options: Sequence[Option], *, allow_other: bool = True,
             instructions: str = "") -> Pick:
        check_options(options, allow_other)
        vectors = self.embedder.embed([text] + [self._option_text(o) for o in options])
        similarities = [cosine(vectors[0], v) for v in vectors[1:]]
        keys = [o.key for o in options]
        if allow_other:
            similarities.append(self.other_similarity)
            keys.append(OTHER)
        top = max(similarities)
        weights = [math.exp(self.temperature * (s - top)) for s in similarities]
        total = sum(weights)
        probabilities = {k: w / total for k, w in zip(keys, weights)}
        winner = max(range(len(keys)), key=lambda i: (similarities[i], -i))        # ties go to the earliest entry
        return Pick(key=None if keys[winner] == OTHER else keys[winner], probabilities=probabilities,
                    confidence=probabilities[keys[winner]])

    async def apick(self, text: str, options: Sequence[Option], *, allow_other: bool = True,
                    instructions: str = "") -> Pick:
        return await asyncio.to_thread(self.pick, text, options, allow_other=allow_other, instructions=instructions)

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        if not texts:
            return []
        query_vector = self.embedder.embed([query], kind="query")[0]
        return [max(0.0, cosine(query_vector, v)) for v in self.embedder.embed(texts)]

    async def ascore(self, query: str, texts: Sequence[str]) -> list[float]:
        return await asyncio.to_thread(self.score, query, texts)
