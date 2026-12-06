"""
    GraphStore - store the Concept Indexing Graph
"""
from pathlib import Path

from ladygraph.core.merge import apply_contribution
from ladygraph.core.model import Concept, Contribution, ContextChoice, DocVersion
from ladygraph.core.normalize import for_matching
from ladygraph.core.query import Hit, Query
from ladygraph.core.registry import ContextRegistry


class InMemoryStore:
    """An in-memory GraphStore: for tests and dry runs. Nothing survives the process.

    It applies Contributions with the ownership rules in core/merge.py. Search and
    export need a real store, so they raise.
    """
    def __init__(self):
        self._concepts: dict[str, Concept] = {}
        self._versions: dict[tuple[str, str], DocVersion] = {}
        self._pinned: dict[tuple[str, str], dict[tuple[str, str], ContextChoice]] = {}   # (passage, word) -> choice
        self._registries: dict[str, ContextRegistry] = {}

    @property
    def concepts(self) -> dict[str, Concept]:
        return self._concepts

    def apply(self, contribution: Contribution) -> None:
        # The store keeps its own copy: the caller may change its objects afterwards (a database would not share them).
        c = contribution.model_copy(deep=True)
        # Atomic: check everything that can be refused before changing anything. Otherwise a context from another
        # scope would be refused only after the concepts and the version had already been written.
        for ctx in c.contexts:
            if ctx.scope != c.scope:
                raise ValueError(f"context {ctx.id} is in scope {ctx.scope}, not {c.scope}")
        self._concepts = apply_contribution(self._concepts, c).concepts
        self._versions[(c.scope, c.unit)] = c.version
        pinned = self._pinned.setdefault((c.scope, c.unit), {})
        replaced = None if c.replaces is None else set(c.replaces)
        for key in [k for k in pinned if replaced is None or k[0] in replaced]:
            del pinned[key]                       # choices of replaced passages are re-sent by the extractor
        for choice in c.choices:
            pinned[(choice.passage_fingerprint, for_matching(choice.word))] = choice
        registry = self.registry(c.scope)
        for ctx in c.contexts:
            registry.add(ctx)

    def drop_unit(self, scope: str, unit: str) -> None:
        nothing = Contribution(scope=scope, unit=unit, version=DocVersion(file="", metadata="", passages=""),
                               replaces=None, access_labels=[], stale_after=None, concepts=[])
        self._concepts = apply_contribution(self._concepts, nothing).concepts
        self._versions.pop((scope, unit), None)
        self._pinned.pop((scope, unit), None)

    def versions(self, scope: str) -> dict[str, DocVersion]:
        return {unit: v for (s, unit), v in self._versions.items() if s == scope}

    def pinned(self, scope: str, unit: str) -> list[ContextChoice]:
        return list(self._pinned.get((scope, unit), {}).values())

    def known_types(self, scope: str) -> dict[str, str]:
        return {cid: c.type for cid, c in self._concepts.items() if c.scope == scope}

    def registry(self, scope: str) -> ContextRegistry:
        return self._registries.setdefault(scope, ContextRegistry(scope, []))

    def concepts_in(self, scope: str) -> list[Concept]:
        return [c for c in self._concepts.values() if c.scope == scope]

    def search(self, q: Query) -> list[Hit]:
        raise NotImplementedError("InMemoryStore has no search of its own; use retrieval.Searcher(store, ...)")

    def export(self, scope: str, path: Path) -> None:
        raise NotImplementedError("InMemoryStore has no export; use a real GraphStore")
