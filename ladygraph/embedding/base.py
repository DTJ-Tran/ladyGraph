"""Helpers for anything that implements `core.pipeline.Embedder`.

The Protocol itself lives in `core/pipeline.py` with the other pipeline interfaces (INTERFACE.md section 6). This
file holds what every embedder and every caller needs: the error type, vector math, and a check that a batch of
vectors keeps the Protocol's contract. Nothing here imports a model or an SDK.
"""
from __future__ import annotations

import math
from collections.abc import Sequence

UNIT_TOLERANCE = 1e-3


class EmbeddingError(Exception):
    """The call failed (model error, timeout, bad answer) after the adapter's own retries."""


def norm(vector: Sequence[float]) -> float:
    return math.sqrt(sum(x * x for x in vector))


def normalize(vector: Sequence[float]) -> list[float]:
    """Scale to unit length. The zero vector stays zero, so an empty text never raises."""
    length = norm(vector)
    return [x / length for x in vector] if length > 0 else [0.0] * len(vector)


def dot(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b):
        raise ValueError(f"vectors differ in length: {len(a)} and {len(b)}")
    return sum(x * y for x, y in zip(a, b))


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine similarity for any two vectors. For unit vectors this equals `dot`."""
    na, nb = norm(a), norm(b)
    return dot(a, b) / (na * nb) if na > 0 and nb > 0 else 0.0


def check_vectors(vectors: Sequence[Sequence[float]], count: int, dimensions: int | None = None) -> list[list[float]]:
    """Verify a batch against the Protocol's contract and return it as lists.

    Every adapter calls this on what a model or endpoint returned, so a bad answer surfaces as `EmbeddingError`
    at the boundary and never as a wrong search result later.
    """
    if len(vectors) != count:
        raise EmbeddingError(f"expected {count} vectors, got {len(vectors)}")
    result = [list(map(float, v)) for v in vectors]
    size = dimensions if dimensions is not None else (len(result[0]) if result else None)
    for i, vector in enumerate(result):
        if len(vector) != size:
            raise EmbeddingError(f"vector {i} has {len(vector)} values, expected {size}")
        if any(math.isnan(x) or math.isinf(x) for x in vector):
            raise EmbeddingError(f"vector {i} has a NaN or infinite value")
        length = norm(vector)
        if length > 0 and abs(length - 1.0) > UNIT_TOLERANCE:
            raise EmbeddingError(f"vector {i} is not unit length ({length:.4f}); normalize before returning it")
    return result
