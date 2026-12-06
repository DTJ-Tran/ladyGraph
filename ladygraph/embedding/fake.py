"""Embedders for tests and for running with no model.

`HashEmbedder` is lexical: texts that share words get similar vectors, and it needs no download or network. That
makes search tests meaningful without a model, but it knows nothing about meaning, so it must not be used to judge
retrieval quality. `TableEmbedder` returns exact vectors you choose, for tests that need to control the geometry.
"""
from __future__ import annotations

import hashlib
import re
import unicodedata
from collections.abc import Sequence

from ladygraph.core.pipeline import EmbedKind
from ladygraph.embedding.base import normalize

_TOKEN = re.compile(r"\w+", re.UNICODE)


def _bucket(feature: str, dimensions: int) -> tuple[int, float]:
    """A stable bucket and sign for a feature. `hash()` is salted per process, so it is not used."""
    digest = hashlib.blake2b(feature.encode(), digest_size=8).digest()
    value = int.from_bytes(digest, "big")
    return value % dimensions, 1.0 if (value >> 63) & 1 else -1.0


class HashEmbedder:
    """Signed feature hashing of words and character trigrams, L2 normalized. Deterministic across runs."""

    def __init__(self, dimensions: int = 256, *, trigram_weight: float = 0.5):
        self.dimensions = dimensions
        self.trigram_weight = trigram_weight
        self.model = f"fake/hash-{dimensions}"
        self.calls: list[tuple[list[str], EmbedKind]] = []

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        for token in _TOKEN.findall(unicodedata.normalize("NFC", text).lower()):
            features = [(token, 1.0)]
            padded = f"#{token}#"
            features += [(padded[i:i + 3], self.trigram_weight) for i in range(len(padded) - 2)]
            for feature, weight in features:
                index, sign = _bucket(feature, self.dimensions)
                vector[index] += sign * weight
        return normalize(vector)

    def embed(self, texts: Sequence[str], *, kind: EmbedKind = "document") -> list[list[float]]:
        self.calls.append((list(texts), kind))
        return [self._vector(t) for t in texts]

    async def aembed(self, texts: Sequence[str], *, kind: EmbedKind = "document") -> list[list[float]]:
        return self.embed(texts, kind=kind)


class TableEmbedder:
    """Returns the vector you registered for each text. An unknown text is a test bug and raises."""

    def __init__(self, vectors: dict[str, Sequence[float]], model: str = "fake/table"):
        self.model = model
        self.table = {text: normalize(v) for text, v in vectors.items()}
        self.dimensions = len(next(iter(self.table.values()))) if self.table else None
        self.calls: list[tuple[list[str], EmbedKind]] = []

    def embed(self, texts: Sequence[str], *, kind: EmbedKind = "document") -> list[list[float]]:
        self.calls.append((list(texts), kind))
        missing = [t for t in texts if t not in self.table]
        if missing:
            raise AssertionError(f"TableEmbedder has no vector for {missing[0]!r}")
        return [list(self.table[t]) for t in texts]

    async def aembed(self, texts: Sequence[str], *, kind: EmbedKind = "document") -> list[list[float]]:
        return self.embed(texts, kind=kind)
