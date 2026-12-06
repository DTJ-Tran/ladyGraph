"""The Context registry and candidate ranking (INTERFACE §3, "Context").

Ranking narrows and orders candidates; it never decides. The extractor chooses
among the returned candidates or creates a new draft Context.
"""
from dataclasses import dataclass
from math import sqrt

from .model import Context

METADATA_BOOST = 0.05
SECTION_BOOST = 0.10
BEAM = 3


@dataclass(frozen=True)
class Candidate:
    context: Context
    score: float


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = sqrt(sum(x * x for x in a))
    nb = sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


class ContextRegistry:
    def __init__(self, scope: str, contexts: list[Context]):
        if any(c.scope != scope for c in contexts):
            raise ValueError("a registry holds contexts of one scope only")
        self.scope = scope
        self._by_id = {c.id: c for c in contexts}

    def copy(self) -> "ContextRegistry":
        """An independent registry with the same contexts, so a caller can add drafts without side effects."""
        return ContextRegistry(self.scope, list(self._by_id.values()))

    def get(self, context_id: str) -> Context | None:
        return self._by_id.get(context_id)

    def add(self, context: Context) -> None:
        if context.scope != self.scope:
            raise ValueError(f"context {context.id} is in scope {context.scope}, not {self.scope}")
        self._by_id.setdefault(context.id, context)

    def children(self, parent: str | None) -> list[Context]:
        return [c for c in self._by_id.values() if c.parent == parent]

    def depth(self, context_id: str) -> int:
        """1 for a top-level context, 2 for its children, and so on. Derived from the parents, so it never goes stale."""
        depth, node = 0, self._by_id.get(context_id)
        while node is not None:
            depth += 1
            node = self._by_id.get(node.parent) if node.parent else None
        return depth

    def path(self, context_id: str) -> list[str]:
        """Labels from the top level down to this context."""
        labels, node = [], self._by_id.get(context_id)
        while node is not None:
            labels.append(node.label)
            node = self._by_id.get(node.parent) if node.parent else None
        return labels[::-1]

    def rank(self, parents: list[str | None], vector: list[float] | None,
             metadata: dict[str, list[str] | str], section: str = "",
             k: int = BEAM) -> list[Candidate]:
        """Top-k children of `parents`: vector similarity, plus a boost when the
        document metadata matches and a larger one when the section matches.
        Ties break on the older context, so ranking is deterministic."""
        wanted = {key: set(v if isinstance(v, list) else [v]) for key, v in metadata.items()}
        scored = []
        for parent in parents:
            for ctx in self.children(parent):
                score = _cosine(vector, ctx.embedding) if vector and ctx.embedding else 0.0
                if any(wanted.get(key, set()) & set(vals) for key, vals in ctx.metadata_seen.items()):
                    score += METADATA_BOOST
                if section and section in ctx.metadata_seen.get("section", []):
                    score += SECTION_BOOST
                scored.append(Candidate(ctx, score))
        scored.sort(key=lambda c: (-c.score, c.context.created_at, c.context.id))
        return scored[:k]
