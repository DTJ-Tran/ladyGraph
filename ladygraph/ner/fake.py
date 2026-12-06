"""A scripted tagger for tests: it finds the phrases it was given, under the labels it was given."""
from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence

from ladygraph.ner.base import NerError, Span
from ladygraph.ner.labels import merge_spans


class FakeSpanTagger:
    """`rules`: label -> phrases to find (case-sensitive, every occurrence). `labels_per_call` and `max_chars` behave like a model's fixed
    sizes: too many labels raise `NerError`, a longer text is skipped (None). Every call is recorded in `calls`."""

    def __init__(self, rules: Mapping[str, Sequence[str]], *, labels_per_call: int | None = None, max_chars: int | None = None, score: float = 0.9):
        self.rules, self.labels_per_call, self.max_chars, self.score = dict(rules), labels_per_call, max_chars, score
        self.calls: list[dict] = []

    def recognize(self, texts: Sequence[str], labels: Sequence[str], *, threshold: float = 0.5, flat: bool = True) -> list[list[Span] | None]:
        self.calls.append({"texts": list(texts), "labels": list(labels), "threshold": threshold, "flat": flat})
        if self.labels_per_call is not None and len(labels) > self.labels_per_call:
            raise NerError(f"this tagger carries {self.labels_per_call} labels per call, got {len(labels)}")
        out: list[list[Span] | None] = []
        for text in texts:
            if self.max_chars is not None and len(text) > self.max_chars:
                out.append(None)
                continue
            found = []
            for label in labels:
                for phrase in self.rules.get(label, ()):
                    start = text.find(phrase)
                    while start >= 0:
                        found.append(Span(start, start + len(phrase), phrase, label, self.score))
                        start = text.find(phrase, start + 1)
            out.append(merge_spans([[s for s in found if s.score >= threshold]], flat=flat))
        return out

    async def arecognize(self, texts: Sequence[str], labels: Sequence[str], *, threshold: float = 0.5, flat: bool = True) -> list[list[Span] | None]:
        return await asyncio.to_thread(self.recognize, texts, labels, threshold=threshold, flat=flat)
